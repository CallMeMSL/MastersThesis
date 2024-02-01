### Linux
make sure that you have the correct PyTorch version installed.
(Change this command accordingly if you need a different cuda version)

Run all of these commands in a virtual env! Use Python 3.10 or 3.11!

`pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall`


```bash
export LIBTORCH_USE_PYTORCH=1
cd aalto_pq_dataset
maturin develop -r 
```