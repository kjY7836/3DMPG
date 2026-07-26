"""
LMDB 数据集类：用于从 LMDB 文件加载分子数据
"""
import io
import lmdb
import pickle
import numpy as np
import random
from itertools import islice
from rdkit import Chem
from torch.utils.data import Dataset
from utils.molecular_utils import ensure_3d_coords


class _NumpyCoreCompatUnpickler(pickle.Unpickler):
    """Read NumPy 2.x pickles in environments that still use NumPy 1.x."""

    def find_class(self, module, name):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def _pickle_loads_compat(payload):
    try:
        return pickle.loads(payload)
    except ModuleNotFoundError as exc:
        if not exc.name or not exc.name.startswith("numpy._core"):
            raise
        return _NumpyCoreCompatUnpickler(io.BytesIO(payload)).load()


class SequentialLMDBKeys:
    """Range-like LMDB key view for databases keyed by b"0" ... b"N-1"."""

    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if idx < 0:
            idx += self.length
        if idx < 0 or idx >= self.length:
            raise IndexError(idx)
        return str(idx).encode("ascii")


class LMDBDataset(Dataset):
    """
    LMDB 数据集类
    支持从 LMDB 文件加载分子数据并转换为训练所需的格式
    支持多进程：每个 worker 创建独立的 LMDB 连接
    """
    
    def __init__(self, lmdb_path, max_samples=None, check_order=False):
        """
        Args:
            lmdb_path: LMDB 文件路径
            max_samples: 最大样本数（None 表示使用全部）
            check_order: 是否检查原子顺序一致性
        """
        self.lmdb_path = lmdb_path
        self.max_samples = max_samples
        self.check_order = check_order
        
        # 延迟初始化：不在 __init__ 中打开 LMDB（避免多进程问题）
        self.env = None
        self.keys = None
        
        # 先打开一次获取键列表（主进程）
        temp_env = lmdb.open(
            lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,  # 启用预读加速
            meminit=False,
            max_readers=256,
            map_size=1099511627776 * 2,  # 2TB map size for large datasets
        )
        with temp_env.begin() as txn:
            entry_count = txn.stat()["entries"]
            key_count = min(entry_count, max_samples) if max_samples is not None else entry_count
            # Large pretraining LMDBs use contiguous integer keys. Avoid
            # enumerating and storing tens of millions of byte strings.
            is_sequential = (
                entry_count == 0
                or (
                    txn.get(b"0") is not None
                    and txn.get(str(entry_count - 1).encode("ascii")) is not None
                )
            )
            if is_sequential:
                self.keys = SequentialLMDBKeys(key_count)

            # 使用 tqdm 显示进度（对于大数据集很有用）
            try:
                if is_sequential:
                    raise StopIteration
                from tqdm import tqdm
                cursor = txn.cursor()
                # 先获取总数（如果可能）
                try:
                    stat = txn.stat()
                    total = stat['entries']
                except:
                    total = None

                target_total = (
                    min(total, max_samples)
                    if total is not None and max_samples is not None
                    else max_samples if max_samples is not None
                    else total
                )
                key_iter = cursor.iternext(values=False)
                if max_samples is not None:
                    key_iter = islice(key_iter, max_samples)
                
                if target_total and target_total > 1000:  # 降低阈值，让进度条更早显示（1000以上就显示）
                    self.keys = [key for key in tqdm(key_iter, total=target_total, desc=f"Loading LMDB keys from {lmdb_path}")]
                else:
                    # 即使总数未知，也尝试显示进度（使用动态更新）
                    if total is None and max_samples is None:
                        # 如果无法获取总数，先快速遍历一次估算
                        cursor_copy = txn.cursor()
                        estimated_total = sum(1 for _ in cursor_copy.iternext(values=False))
                        if estimated_total > 1000:
                            cursor = txn.cursor()
                            self.keys = [key for key in tqdm(cursor.iternext(values=False), total=estimated_total, desc=f"Loading LMDB keys from {lmdb_path}")]
                        else:
                            self.keys = list(cursor.iternext(values=False))
                    else:
                        self.keys = list(key_iter)
            except StopIteration:
                pass
            except ImportError:
                # 如果没有 tqdm，回退到原始方法
                key_iter = txn.cursor().iternext(values=False)
                if max_samples is not None:
                    key_iter = islice(key_iter, max_samples)
                self.keys = list(key_iter)
        temp_env.close()
        
        if max_samples is not None and not isinstance(self.keys, SequentialLMDBKeys):
            self.keys = self.keys[:max_samples]
        
        print(f"LMDB 数据集: {len(self.keys)} 个样本")
    
    def _get_env(self):
        """延迟初始化 LMDB 环境（每个 worker 独立）"""
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=True,  # 启用预读加速
                meminit=False,
                max_readers=256,
                map_size=1099511627776 * 2,  # 2TB map size for large datasets
            )
        return self.env
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        key = self.keys[idx]
        
        # 延迟初始化环境（每个 worker 独立）
        env = self._get_env()
        # 使用 buffers=True 启用缓冲，加速读取
        with env.begin(buffers=True) as txn:
            datapoint_pickled = txn.get(key)
            if datapoint_pickled is None:
                raise KeyError(f"Key not found: {key}")
            data = _pickle_loads_compat(datapoint_pickled)
        
        return data
    
    def convert_to_rdkit(self, data):
        """
        将 LMDB 数据转换为 RDKit 分子对象和坐标
        
        Args:
            data: LMDB 数据字典 {atoms, coordinates, smi}
        
        Returns:
            mol: RDKit 分子对象
            coords: 坐标数组 (N, 3)
        """
        # 从 SMILES 创建分子
        smi = data.get('smi', '')
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, None
        
        # 添加氢原子
        mol = Chem.AddHs(mol)
        
        # 获取坐标
        coordinates = data.get('coordinates', [])
        if len(coordinates) == 0:
            return None, None
        
        # 随机选择一个构象的坐标
        coords_raw = random.choice(coordinates)
        
        # 确保坐标是 numpy 数组格式
        if isinstance(coords_raw, list):
            coords = np.array(coords_raw, dtype=np.float32)
        elif isinstance(coords_raw, np.ndarray):
            coords = coords_raw.astype(np.float32)
        else:
            try:
                coords = np.array(coords_raw, dtype=np.float32)
            except:
                return None, None
        
        # 确保坐标是 2D 数组 (N, 3)
        if coords.ndim == 1:
            if len(coords) % 3 == 0:
                coords = coords.reshape(-1, 3)
            else:
                return None, None
        elif coords.ndim != 2 or coords.shape[1] != 3:
            return None, None
        
        # 确保坐标数量与原子数匹配
        if len(coords) != mol.GetNumAtoms():
            # 如果坐标数量不匹配，尝试从 SMILES 生成 3D 坐标
            mol = ensure_3d_coords(mol)
            if mol is None:
                return None, None
            conf = mol.GetConformer()
            coords = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())], dtype=np.float32)
        else:
            # 设置坐标到分子
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i in range(len(coords)):
                coord = coords[i]
                if isinstance(coord, np.ndarray):
                    conf.SetAtomPosition(i, coord.tolist())
                else:
                    conf.SetAtomPosition(i, list(coord))
            mol.AddConformer(conf)
        
        return mol, coords
    
    def close(self):
        """关闭 LMDB 环境"""
        if hasattr(self, 'env') and self.env is not None:
            try:
                self.env.close()
            except:
                pass
            self.env = None
    
    def __del__(self):
        """析构函数"""
        try:
            self.close()
        except:
            pass
