#python 3.8

import torch
from pathlib import Path
from numpy import ndarray
from Action import Action
from pickle import load, dump, HIGHEST_PROTOCOL

from MuZeroConfig import MuZeroConfig
from NeuralNetworks import Representation, Prediction, Dynamics

class Network(torch.nn.Module):
    def __init__(self, config: MuZeroConfig,
                 representation: Representation = Representation,
                 prediction: Prediction = Prediction,
                 dynamics: Dynamics = Dynamics):
        
        super().__init__()

        self.representation = representation(config.latent_channels,
                                             config.channels,
                                             config.consider_backward_states * 2 + 1
                                             ).to(config.torch_device)

        self.dynamics = dynamics(config.latent_channels,
                                 config.channels
                                 ).to(config.torch_device)

        self.prediction = prediction(config.latent_channels,
                                     config.board_rows,
                                     config.board_cols,
                                     config.action_space_size
                                     ).to(config.torch_device)

        self.steps = 0

    def initial_inference(self, config: MuZeroConfig, image):
        if type(image) is ndarray:
            image = torch.from_numpy(image).to(config.torch_device)

            if image.ndim != 4:
                image = image.unsqueeze(0)
            
        # representation + prediction function
        hidden_state = self.representation(image)
        policy, value = self.prediction(hidden_state)
        return hidden_state, policy, value
    
    def recurrent_inference(self, config: MuZeroConfig, hidden_state, action: Action):
        # dynamics + prediction function
        action_representation = torch.from_numpy(action.representation(config.board_rows, config.board_cols)).to(config.torch_device)
        
        if hidden_state.ndim == 3:
            hidden_state = hidden_state.unsqueeze(0)
        if action_representation.ndim == 3:
            action_representation = action_representation.unsqueeze(0)

        hidden_state = self.dynamics(hidden_state, action_representation)
        policy, value = self.prediction(hidden_state)
        return hidden_state, policy, value

def getOptimizer(config, network):
    optimizer = torch.optim.SGD(network.parameters(), lr = config.lr_init, weight_decay = config.weight_decay, momentum = config.momentum)
    return optimizer

def saveNetwork(file_network: str, network: Network, optimizer: torch.optim = None, games = None, data_dir: str = 'Data'):
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    network_path = Path(file_network)
    if not network_path.is_absolute() and network_path.parent == Path('.'):
        network_path = data_path / network_path

    torch.save(network, network_path)
    if optimizer is not None:
        torch.save(optimizer, data_path / 'optimizer')
    if games is not None:
        with open(data_path / 'games', 'wb') as handle:
            dump(games, handle, protocol = HIGHEST_PROTOCOL)

def loadNetwork(config: MuZeroConfig, file_network: str = None, file_optimizer: str = None):
    network = None
    data_path = Path(config.data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    if file_network is None:
        checkpoints = []
        for checkpoint in data_path.iterdir():
            try:
                step = int(checkpoint.name)
            except ValueError:
                continue

            if checkpoint.is_file():
                checkpoints.append((step, checkpoint))
        if checkpoints:
            file_network = str(max(checkpoints, key=lambda item: item[0])[1])
        else:
            file_network = str(data_path / '0')
            network = Network(config).to(config.torch_device)
    
    network_path = Path(file_network)
    if not network_path.is_absolute() and network_path.parent == Path('.'):
        network_path = data_path / network_path

    if network is None:
        try:
            network = torch.load(network_path, map_location=config.torch_device, weights_only=False)
        except TypeError:
            network = torch.load(network_path, map_location=config.torch_device)

    try:
        step = int(network_path.name)
    except ValueError:
        step = 0

    optimizer_path = data_path / file_optimizer if file_optimizer else data_path / 'optimizer'

    if optimizer_path.is_file():
        try:
            optimizer = torch.load(optimizer_path, map_location=config.torch_device, weights_only=False)
        except TypeError:
            optimizer = torch.load(optimizer_path, map_location=config.torch_device)
    else:
        optimizer = getOptimizer(config, network)

    games = []
    if (data_path / 'games').is_file():
        with open(data_path / 'games', 'rb') as handle:
            games = load(handle)
    
    return step, network.to(config.torch_device), optimizer, games

