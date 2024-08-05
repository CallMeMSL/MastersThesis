use std::collections::VecDeque;
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, Sender};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use tch::{Device, Tensor};

use crate::dataset::{TlDataset, TlTensors};
use crate::TlDataloaderError;

pub struct ReadOnlyTensor(pub Tensor);
unsafe impl Send for ReadOnlyTensor {}
unsafe impl Sync for ReadOnlyTensor {}

struct IndexSampler {
    index_batches: VecDeque<Vec<usize>>,
    batch_size: usize,
    dataset_length: usize,
    is_random: bool,
    rng: ChaCha8Rng,
}

impl IndexSampler {
    pub fn new(
        dataset_length: usize,
        batch_size: usize,
        is_random: bool,
        seed: Option<u64>,
    ) -> Self {
        let rng = match seed {
            None => ChaCha8Rng::from_entropy(),
            Some(s) => ChaCha8Rng::seed_from_u64(s),
        };
        let num_unique_batches = (dataset_length as f32 / batch_size as f32).ceil() as usize;
        let index_batches = VecDeque::with_capacity(num_unique_batches);
        let mut sampler = Self {
            index_batches,
            batch_size,
            dataset_length,
            is_random,
            rng,
        };
        sampler.generate_new_batches();
        sampler
    }

    pub fn get_next_batch(&mut self) -> Vec<usize> {
        let batch = self.index_batches.pop_front().unwrap();
        // we can unwrap above because of this check
        if self.index_batches.is_empty() {
            self.generate_new_batches();
        }
        batch
    }

    fn generate_new_batches(&mut self) {
        let mut indices: Vec<_> = (0..self.dataset_length).collect();
        if self.is_random {
            indices.shuffle(&mut self.rng);
        }
        let mut i = 0;
        while i < self.dataset_length {
            let mut batch = Vec::new();
            for _ in 0..self.batch_size {
                if i >= self.dataset_length {
                    break;
                }
                batch.push(indices[i]);
                i += 1;
            }
            self.index_batches.push_back(batch);
        }
    }
}

pub struct TlDataLoader {
    _dataset: Arc<TlDataset>, // just to make sure that the tensors are not freed
    batch_size: usize,
    num_workers: usize,
    prefetch_factor: usize,
    length: usize,
    iterator_receiver: Receiver<ReadOnlyTensor>, // necessary since Receiver is !Sync
}

impl TlDataLoader {
    pub fn new(
        dataset: impl Into<Arc<TlDataset>>,
        batch_size: usize,
        num_workers: usize,
        shuffle: bool,
        prefetch_factor: usize,
        seed: Option<u64>,
    ) -> Result<Self, TlDataloaderError> {
        let dataset = dataset.into();
        if batch_size == 0 || num_workers > batch_size {
            return Err(TlDataloaderError::InvalidBatchSize);
        }
        let dataset_len = dataset.get_len();
        let length = dataset_len.div_ceil(batch_size);
        let (iterator_sender, iterator_receiver) = crossbeam_channel::bounded(prefetch_factor);
        let dataset_clone = Arc::clone(&dataset);
        thread::spawn(move || {
            main_background_thread(
                Arc::clone(&dataset_clone),
                batch_size,
                num_workers,
                shuffle,
                seed,
                iterator_sender,
            )
        });
        Ok(Self {
            _dataset: dataset,
            batch_size,
            num_workers,
            prefetch_factor,
            length,
            iterator_receiver,
        })
    }

    pub fn get_len(&self) -> usize {
        self.length
    }

    pub fn get_batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn get_num_workers(&self) -> usize {
        self.num_workers
    }

    pub fn get_prefetch_factor(&self) -> usize {
        self.prefetch_factor
    }
}

impl Iterator for TlDataLoader {
    type Item = ReadOnlyTensor;

    fn next(&mut self) -> Option<Self::Item> {
        // a tokio Receiver would be a better fit here, since it takes &mut self for recv() but is Sync
        self.iterator_receiver.recv().ok()
    }
}

fn main_background_thread(
    dataset: Arc<TlDataset>,
    batch_size: usize,
    num_workers: usize,
    shuffle: bool,
    seed: Option<u64>,
    iterator_sender: Sender<ReadOnlyTensor>,
) {
    let mut sampler = IndexSampler::new(dataset.get_len(), batch_size, shuffle, seed);
    let concat_dimension = if dataset.get_is_fit() { 1 } else { 0 };
    let mut index_senders = Vec::with_capacity(num_workers);
    let mut tensor_receivers = Vec::with_capacity(num_workers);
    for _ in 0..num_workers {
        let dataset = Arc::clone(&dataset);
        let (index_sender, index_receiver) = crossbeam_channel::bounded(1);
        let (tensor_sender, tensor_receiver) = crossbeam_channel::bounded(1);
        thread::spawn(move || {
            worker_thread(dataset, concat_dimension, index_receiver, tensor_sender, seed)
        });
        index_senders.push(index_sender);
        tensor_receivers.push(tensor_receiver);
    }
    'training: loop {
        let batch = sampler.get_next_batch();
        let chunk_size = (batch.len() as f32 / num_workers as f32).ceil() as usize;
        for (i, sender) in index_senders.iter().enumerate() {
            let start = i * chunk_size;
            let end = start + chunk_size;
            let batch_slice = match batch.get(start..end) {
                Some(slice) => slice.to_vec(),
                None => batch[start..].to_vec(), // last worker might receive a smaller chunk
            };
            if sender.send(batch_slice).is_err() {
                break 'training;
            };
        }
        let mut tensor_parts = Vec::with_capacity(num_workers);
        for receiver in tensor_receivers.iter() {
            let batch_chunk_tensor = match receiver.recv() {
                Ok(tensor) => tensor,
                Err(_) => break 'training,
            };
            tensor_parts.push(batch_chunk_tensor);
        }
        let unpacked_tensor_parts = tensor_parts.into_iter().map(|t| t.0).collect::<Vec<_>>();
        let batch_tensor =
            Tensor::cat(&unpacked_tensor_parts, concat_dimension).to(Device::cuda_if_available());
        if iterator_sender.send(ReadOnlyTensor(batch_tensor)).is_err() {
            break 'training;
        };
    }
}

fn worker_thread(
    dataset: Arc<TlDataset>,
    concat_dimension: i64,
    index_receiver: Receiver<Vec<usize>>,
    tensor_sender: Sender<ReadOnlyTensor>,
    seed: Option<u64>,
) {
    let mut rng = match seed {
        None => ChaCha8Rng::from_entropy(),
        Some(s) => ChaCha8Rng::seed_from_u64(s),
    };
    while let Ok(indices) = index_receiver.recv() {
        let mut tensors = Vec::with_capacity(indices.len());
        for index in indices {
            let get_item_result = dataset.get_item(index, &mut rng);
            let aalto_tensors = get_item_result.unwrap(); // just let it panic
            let chunk = match aalto_tensors {
                // Dim: [3, 1, seq_len, num_features] -> concat at dim 1
                TlTensors::Fit {
                    anchor,
                    positive,
                    negative,
                } => Tensor::stack(&[anchor, positive, negative], 0).unsqueeze(1),
                // Dim: [1, seq_len, num_features] -> concat at dim 0
                TlTensors::Test(item) => item.unsqueeze(0),
            };
            tensors.push(chunk);
        }
        let batch_chunk_tensor = Tensor::cat(&tensors, concat_dimension);
        if tensor_sender
            .send(ReadOnlyTensor(batch_chunk_tensor))
            .is_err()
        {
            break;
        };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::dataloader::{IndexSampler, TlDataLoader};
    use crate::get_dataset;

    #[test]
    fn test_sampler() {
        let data_len = 48;
        let batch_size = 7;
        let mut index_sampler = IndexSampler::new(data_len, batch_size, false, None);
        let indices = index_sampler.get_next_batch();
        assert_eq!(batch_size, indices.len());
    }

    #[test]
    fn test_dataloader() {
        let dataset = Arc::new(get_dataset().unwrap());
        let batch_size = 7;
        let full_batches = dataset.get_len() / batch_size;
        let d_len = dataset.get_len();
        println!("d_len: {}", d_len);
        println!("full b: {}", full_batches);
        let remainder = dataset.get_len() % batch_size;
        println!("rem b: {}", remainder);
        let num_workers = 3;
        let shuffle = false;
        let prefetch_factor = 2;
        let mut dataloader = TlDataLoader::new(
            dataset.clone(),
            batch_size,
            num_workers,
            shuffle,
            prefetch_factor,
            None,
        )
            .unwrap();
        for _ in 0..full_batches {
            let batch = dataloader.next().unwrap().0;
            let bbb = batch.size();
            println!("{:?}", bbb);
            assert_eq!(batch_size as i64, batch.size()[1])
        }
        if remainder != 0 {
            let final_batch_piece = dataloader.next().unwrap().0;
            assert_eq!(remainder as i64, final_batch_piece.size()[1])
        }
    }
}
