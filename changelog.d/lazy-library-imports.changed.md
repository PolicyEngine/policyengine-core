Importing `policyengine_core` no longer loads h5py, huggingface_hub, psutil, pyvis or requests: each loads inside the function that needs it.
