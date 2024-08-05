use rand::Rng;
use rand_chacha::ChaCha8Rng;
use tch::{IndexOp, Tensor};

use crate::TlDataloaderError;

pub fn deterministic_slice(t: &Tensor, seq_len: i64) -> Result<Tensor, TlDataloaderError> {
    let start = 0;
    let end = seq_len;
    perform_slice(t, start, end)
}

pub fn random_slice(
    t: &Tensor,
    seq_len: i64,
    rng: &mut ChaCha8Rng,
) -> Result<Tensor, TlDataloaderError> {
    let t_len = t.size()[0];
    let start = rng.gen_range(0..=(t_len - seq_len));
    let end = start + seq_len;
    perform_slice(t, start, end)
}

fn perform_slice(t: &Tensor, start: i64, end: i64) -> Result<Tensor, TlDataloaderError> {
    Ok(t.f_i(start..end)?)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use tch::Tensor;

    use super::*;

    #[test]
    fn test_deterministic_slice() {
        let t = Tensor::from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let seq_len = 3;
        let t_slice = deterministic_slice(&t, seq_len).unwrap();
        assert_eq!(t_slice.size(), vec![seq_len]);
        assert_eq!(t_slice, Tensor::from_slice(&[1, 2, 3]));
    }

    #[test]
    fn test_random_slice() {
        let t = Tensor::from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let seq_len = 3;
        let mut rng = ChaCha8Rng::from_entropy();
        let t_slice = random_slice(&t, seq_len, &mut rng).unwrap();
        assert_eq!(t_slice.size(), vec![seq_len]);
    }

    #[test]
    fn test_invalid_slice() {
        let t = Tensor::from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let seq_len = 20;
        let t_slice = deterministic_slice(&t, seq_len);
        assert!(t_slice.is_err());
    }
}
