import h5py
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset, get_worker_info
from popgenml.data.simulators import MSPrimeSimulator, DiscoalSimulator

class LiveSimulationDataset(IterableDataset):
    """
    An IterableDataset that continuously yields simulated data.
    """
    def __init__(self, simulator, parse_fn, num_simulations=None):
        self.simulator = simulator
        self.parse_fn = parse_fn
        self.num_simulations = num_simulations 

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_seed = torch.initial_seed() % (2**32)
            
            if hasattr(self.simulator, 'set_seed'):
                self.simulator.set_seed(worker_seed)

        sims_run = 0
        while True:
            if self.num_simulations is not None and sims_run >= self.num_simulations:
                break
                
            raw_result = self.simulator.simulate()
            
            parsed_data = self.parse_fn(raw_result)
            
            yield parsed_data
            sims_run += 1

class HDF5ChunkDataset(Dataset):
    """
    Reads individual chunks from an HDF5 file. 
    Handles lazy-loading to ensure compatibility with DataLoader multiprocessing.
    """
    def __init__(self, file_path, split='train'):
        self.file_path = file_path
        self.split = split
        self.h5_file = None
        
        with h5py.File(self.file_path, 'r') as f:
            if self.split not in f:
                raise ValueError(f"Split '{self.split}' not found in HDF5 file.")
            
            self.chunk_keys = list(f[self.split].keys())

    def __len__(self):
        return len(self.chunk_keys)

    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.file_path, 'r')
            
        chunk_name = self.chunk_keys[idx]
        chunk_group = self.h5_file[self.split][chunk_name]
        
        chunk_data = {}
        for key in chunk_group.keys():
            chunk_data[key] = torch.from_numpy(chunk_group[key][:])
            
        return chunk_data

def flatten_chunk_collate_fn(batch):
    """
    By default, DataLoader would stack n_chunks into shape (n_chunks, chunk_size, ...).
    This custom collate function concatenates them along the 0th dimension 
    so the final batch shape is (n_chunks * chunk_size, ...).
    """
    collated_batch = {}
    
    keys = batch[0].keys()
    
    for key in keys:
        collated_batch[key] = torch.cat([chunk[key] for chunk in batch], dim=0)
        
    return collated_batch

class HDF5ChunkLoader(DataLoader):
    """
    A DataLoader subclass that automatically binds the dataset and the collate function.
    """
    def __init__(self, file_path, split='train', n_chunks=4, **kwargs):
        dataset = HDF5ChunkDataset(file_path, split=split)
        
        super().__init__(
            dataset=dataset,
            batch_size=n_chunks,
            collate_fn=flatten_chunk_collate_fn,
            **kwargs
        )
        
        