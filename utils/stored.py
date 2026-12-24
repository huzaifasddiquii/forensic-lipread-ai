"""Pictures that wait on disk. A long video with several people would otherwise fill the memory with face pictures."""


class StoredPicture:
    __slots__ = ("path", "start", "size")

    def __init__(self, path, start, size):
        self.path, self.start, self.size = path, start, size

    def tobytes(self):
        with open(self.path, "rb") as f:
            f.seek(self.start)
            return f.read(self.size)


class PictureStore:
    """Writes pictures one after the other into a single file."""

    def __init__(self, path):
        self.path, self.file, self.size = str(path), open(path, "wb"), 0

    def add(self, data):
        self.file.write(data)
        self.size += len(data)
        return StoredPicture(self.path, self.size - len(data), len(data))

    def close(self):
        self.file.close()
