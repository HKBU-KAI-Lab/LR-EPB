class ServingKVCache:
    def __init__(self, capacity, value_dim):
        self.capacity = capacity
        self.value_dim = value_dim
        self.storage = None

    def update(self, key, value, past):
        tensors = (key, value)
        dims = (2, self.value_dim)
        if self.storage is None:
            assert past is None
            buffers = []
            for tensor, dim in zip(tensors, dims):
                shape = list(tensor.shape)
                shape[dim] = self.capacity
                buffers.append(tensor.new_empty(shape))
            self.storage = tuple(buffers)

        offset = past[0].shape[2] if past is not None else 0
        length = key.shape[2]
        assert (
            offset + length <= self.capacity and value.shape[self.value_dim] == length
        )
        for buffer, tensor, dim in zip(self.storage, tensors, dims):
            buffer.narrow(dim, offset, length).copy_(tensor)
        return tuple(
            buffer.narrow(dim, 0, offset + length)
            for buffer, dim in zip(self.storage, dims)
        )
