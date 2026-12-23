#python 3.8

from Network import Network
from MuZeroConfig import MuZeroConfig
from threading import Lock
from copy import deepcopy

class SharedStorage(object):
    def __init__(self):
        self._networks = {}
        self._lock = Lock()

    def latest_network(self, config: MuZeroConfig) -> Network:
        with self._lock:
            if self._networks:
                return deepcopy(self._networks[max(self._networks.keys())])
            else:
                return Network(config).to(config.torch_device)

    def save_network(self, step: int, network: Network):
        with self._lock:
            self._networks[step] = deepcopy(network)
