#python 3.8

class MinMax(object):
    def __init__(self, minimum: float, maximum: float):
        self.minimum = minimum
        self.maximum = maximum

    def newBoundary(self, x: float):
        self.minimum = x if x < self.minimum else self.minimum
        self.maximum = x if x > self.maximum else self.maximum

    def normalize(self, x: float) -> float:
        return (x - self.minimum) / (self.maximum - self.minimum) if self.maximum > self.minimum else x

def _test():
    assert MinMax(0, 10).normalize(5) == 0.5

if __name__ == '__main__':
    _test()
