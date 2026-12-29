class Failure(Exception):
    """Only fixed codes may cross the server boundary."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(status, code)
        self.status = status
        self.code = code


class DeviceUnavailable(Exception):
    pass
