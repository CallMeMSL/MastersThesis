### How does the Dataloader work during training?

Big box on GIL Thread: Actual Gil Time

```mermaid
sequenceDiagram
    activate GIL Thread
    GIL Thread ->> Main Background Thread: Init all Threads
    deactivate GIL Thread
    loop training
        Main Background Thread ->> Main Background Thread: Sample indices, organize for threads
        Main Background Thread ->> Worker Thread(s): send indices
        Worker Thread(s) ->> Worker Thread(s): Generate Data from Dataset
        Note over GIL Thread: This part is essentially free compute,<br/>since another Thread is using the GIL
        Worker Thread(s) ->> Main Background Thread: Send Tensor slices
        Main Background Thread ->> Main Background Thread: Organize Batches
        activate GIL Thread
        GIL Thread ->> Main Background Thread: __next__()
        Main Background Thread ->> GIL Thread: Send Batches<br/>(sync channel to implement prefetch)
        GIL Thread ->> GIL Thread: Cuda Stuff, forward()
        deactivate GIL Thread
    end
```