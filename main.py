#python 3.8

import numpy as np
from psutil import virtual_memory, cpu_percent
from datetime import datetime
from os import listdir
from pathlib import Path as pathlibPath
from numpy.random import choice
from threading import Thread, Event, Lock
from time import sleep
from copy import deepcopy
from torch import no_grad, from_numpy, cuda, int64, Tensor
from torch.nn.functional import log_softmax

from Games.Othello import Othello
from Games.ConnectFour import ConnectFour
from MuZeroGameWrapper import MuZeroGameWrapper
from Network import Network, getOptimizer, saveNetwork, loadNetwork
from NeuralNetworks import Representation, Prediction, Dynamics, Block
from Action import Action
from Node import Node
from MuZeroConfig import MuZeroConfig
from Player import Player
from MinMax import MinMax
from Storage import SharedStorage
from ReplayBuffer import ReplayBuffer

pathlibPath('Data').mkdir(parents=True, exist_ok=True)
pathlibPath('Games').mkdir(parents=True, exist_ok=True)

def currentTime():
    ram_usage = virtual_memory().percent
    cpu_usage = cpu_percent()
    return f'{datetime.now().strftime("%H:%M:%S")} ram/cpu usage: {ram_usage}/{cpu_usage}:'

def actionIndex(game, coordinates, config):
    if hasattr(game, 'actionIndex'):
        return game.actionIndex(coordinates)
    return coordinates[1] * config.board_cols + coordinates[0]

def muzero(config: MuZeroConfig, game, optimizer, network: Network = None, storage: SharedStorage = None, game_history = None):
    if storage is None:
        storage = SharedStorage()
    if not network:
        network = storage.latest_network(config)
    replay_buffer = ReplayBuffer(config)
    
    if(game_history):
        replay_buffer.buffer = game_history

    num_decimals = 3
    stop_event = Event()
    replay_lock = Lock()

    selfplay_threads = []
    for _ in range(config.num_threads):
        thread = Thread(target = selfPlay, args = (config, storage, replay_buffer, game, stop_event, replay_lock), daemon=True)
        thread.start()
        selfplay_threads.append(thread)

    while len(replay_buffer.buffer) == 0:
        sleep(1)

    for epoch in range(network.steps+1, config.training_steps+1):
        if((epoch - 1) % config.checkpoint_interval == 0 and epoch > 1):
            print(f'{currentTime()} saving network as {config.data_dir}/{epoch-1}')
            saveNetwork(str(epoch-1), network, optimizer, replay_buffer.buffer, config.data_dir)

        #populate replay_buffer with selfplay games
        #if((epoch - 1) % config.refresh_replaybuffer == 0 or len(replay_buffer.buffer) == 0):
            #print(f'{currentTime()} updating replay buffer with {config.num_selfplay} selfplay games')
            #selfPlay(config, storage, replay_buffer, game)

        network.train()

        with replay_lock:
            batch = replay_buffer.sample_batch(config.num_unroll_steps, config.td_steps)
        policy_loss = Tensor([0.]).to(config.torch_device)
        value_loss = Tensor([0.]).to(config.torch_device)

        #run through selected games and calculate loss
        for image, actions, targets in batch:
            #initial inference from current position
            hidden_state, policy, value = network.initial_inference(config, image)

            num_actions = len(actions)
            pred = [[1., value, policy]]

            #step through actions
            for action in actions:
                #recurrent inference from action and previous hidden state
                hidden_state, policy, value = network.recurrent_inference(config, hidden_state, action)

                pred.append([1./num_actions, value, policy])

            #policy & value loss
            for p, t in zip(pred, targets):
                _, prediction_value, prediction_policy = p
                target_value, _, target_policy = t

                value_loss += ((Tensor([target_value]).to(config.torch_device) - prediction_value)**2).sum()

                if(len(target_policy) != 0):
                    target_policy = from_numpy(np.array(target_policy)).to(config.torch_device)
                    log_probs = log_softmax(prediction_policy, dim=1)
                    p_l = -(log_probs * target_policy).sum() / log_probs.shape[1]
                    policy_loss += p_l

        #set gradients to zero
        optimizer.zero_grad()

        #compute gradient of loss tensor with respect to leaves
        (policy_loss + value_loss).backward()

        #step based on gradients
        optimizer.step()
        network.steps += 1

        storage.save_network(epoch-1, network)
        if((epoch) % 1 == 0):
            print(f'{currentTime()} epoch {epoch}/{config.training_steps}, buffer: {len(replay_buffer.buffer)}/{config.window_size}, p_loss: {round(policy_loss.item(), num_decimals)}, v_loss: {round(value_loss.item(), num_decimals)}')
        
    stop_event.set()
    for thread in selfplay_threads:
        thread.join()

    storage.save_network(config.training_steps, network)
    saveNetwork(str(config.training_steps), network, optimizer, replay_buffer.buffer, config.data_dir)

    return storage.latest_network(config)

def selfPlay(config: MuZeroConfig, storage: SharedStorage, replay_buffer: ReplayBuffer, game, stop_event: Event, replay_lock: Lock):
    while not stop_event.is_set():
    #for i in range(1, config.num_selfplay + 1):
        #print(f'{currentTime()} selfplay {i} of {config.num_selfplay}')
        network = storage.latest_network(config)

        wrapper = MuZeroGameWrapper(game, config)
        wrapper = play(wrapper, network, config)

        with replay_lock:
            replay_buffer.save_game(wrapper)

def MCTS(config: MuZeroConfig, root_node: Node, game_wrapper: MuZeroGameWrapper, network: Network, minmax: MinMax):
    game_wrapper_history_len = len(game_wrapper.action_history.history)
    for epoch in range(config.num_simulations):
        node = root_node
        history = game_wrapper.action_history.clone()
        history.history = history.history[:game_wrapper_history_len]
        path = [root_node]
        simulated_game = game_wrapper.game_object()
        for action in history.history:
            simulated_game.makeMove(action.coordinates, action.player.player)

        #traverse the tree by ucb until leaf found
        while node.expanded():
            #select subnode by ucb
            top_score, top_action, top_subnode = -np.inf, None, None

            for action, subnode in node.children:
                pb_c = (np.log((1 + node.visit_count + config.pb_c_base) / config.pb_c_base) + config.pb_c_init) * (
                    np.sqrt(node.visit_count) / (subnode.visit_count + 1))
                score = pb_c * subnode.prior

                if subnode.expanded():
                    qvalue = subnode.discount * subnode.value() + subnode.reward
                    score += minmax.normalize(qvalue)

                if score > top_score:
                    top_score = score
                    top_action = action
                    top_subnode = subnode

            #move to selected node
            node = top_subnode
            path.append(top_subnode)
            history.add_action(top_action)
            simulated_game.makeMove(top_action.coordinates, top_action.player.player)

        #next state based on previous hidden state and action
        if simulated_game.winner is None:
            with no_grad():
                hidden_state, policy, value = network.recurrent_inference(config, path[-2].hidden_state, history.last_action())

            legal_moves = simulated_game.validMoves(simulated_game.current_player)
            actions = [Action(actionIndex(simulated_game, coordinates, config), node.to_play, coordinates)
                       for coordinates in legal_moves]
            next_players = {}
            for action in actions:
                next_game = deepcopy(simulated_game)
                next_game.makeMove(action.coordinates, action.player.player)
                next_player = next_game.current_player if next_game.winner is None else action.player.player
                next_players[action.index] = Player(next_player)
            node.expand(actions, hidden_state, policy, value, next_players)
        else:
            if simulated_game.winner == 0:
                value = Tensor([0.]).to(config.torch_device)
            else:
                value = Tensor([1. if simulated_game.winner == node.to_play.player else -1.]).to(config.torch_device)

        #propagate the evaluation up the tree
        leaf_player = node.to_play.player
        for path_node in reversed(path):
            path_node.visit_count += 1
            path_node.value_sum += value.item() if path_node.to_play.player == leaf_player else -value.item()

            minmax.newBoundary(path_node.discount * path_node.value() + path_node.reward)
            value = path_node.reward - value * config.discount
            leaf_player = -leaf_player

def play(wrapper: MuZeroGameWrapper, network: Network, config: MuZeroConfig):
    while not wrapper.gameOver():
        player = wrapper.currentPlayer()

        action = getMuZeroAction(player, network, config, wrapper)
        
        #execute selected action
        wrapper.performAction(action)

    return wrapper

def getMuZeroAction(player: Player, network: Network, config: MuZeroConfig, wrapper: MuZeroGameWrapper):
    image = wrapper.getImage(wrapper.moves)

    with no_grad():
        hidden_state, policy, value = network.initial_inference(config, image)

    node = Node(0, player, hidden_state)

    #expand node with legal actions
    legal_moves = [
        Action(wrapper.actionIndex(coordinates), node.to_play, coordinates)
        for coordinates in wrapper.legalMoves(wrapper.currentPlayer())
    ]
    next_players = {}
    for action in legal_moves:
        next_game = deepcopy(wrapper.game)
        next_game.makeMove(action.coordinates, action.player.player)
        next_player = next_game.current_player if next_game.winner is None else action.player.player
        next_players[action.index] = Player(next_player)
    node.expand(legal_moves, hidden_state, policy, value, next_players)

    node.addNoise(config)

    #run mcts with node as root
    MCTS(config, node, wrapper, network, MinMax(config.boundary_min, config.boundary_max))

    #select next action based on search statistics
    visit_counts = [(subnode.visit_count, action) for action, subnode in node.children]

    #search statistics
    visits = [v[0] for v in visit_counts]
    actions = [a[1] for a in visit_counts]

    sum_visits = sum(visits)
    if(len(wrapper.action_history.history) < config.softmax_threshold):
        #probability of each node being visited
        probabilities = [x / sum_visits for x in visits]
        #select action based on visit probabilities
        action = np.random.choice(actions, p = probabilities)

    else:
        idx = visits.index(max(visits))
        action = actions[idx]
    
    #save search statistics
    wrapper.saveStats(node)
    return action

def randomvsMuzero(player_random: Player, player_ai: Player, network: Network, config: MuZeroConfig, game = Othello):
    wrapper = MuZeroGameWrapper(game, config)

    while not wrapper.gameOver():
        if(wrapper.currentPlayer() == player_random):
            legal_moves = wrapper.legalMoves(player_random)
            coordinates = legal_moves[choice(len(legal_moves))]
            action = Action(wrapper.actionIndex(coordinates), player_random, coordinates)
        else:
            action = getMuZeroAction(player_ai, network, config, wrapper)
        wrapper.performAction(action)
    return wrapper.game.winner

def muzerovsMuzero(player_1: Player, player_2: Player, network_1: Network, network_2: Network, config: MuZeroConfig, game = Othello):
    wrapper = MuZeroGameWrapper(game, config)

    while not wrapper.gameOver():
        if(wrapper.currentPlayer() == player_1):
            action = getMuZeroAction(player_1, network_1, config, wrapper)
        else:
            action = getMuZeroAction(player_2, network_2, config, wrapper)
        wrapper.performAction(action)
    return wrapper.game.winner

def humanVsMuZero(player_colour: int, network: Network, config: MuZeroConfig, game = Othello):
    wrapper = MuZeroGameWrapper(game, config)
    player_human, player_ai = Player(player_colour), Player(-player_colour)

    while not wrapper.gameOver():
        if(wrapper.currentPlayer() == player_human):
            print(wrapper.game)

            command = 'a0'
            while not wrapper.humanInput(command, player_human):
                prompt = 'Enter a column from 1 to 7: ' if isinstance(wrapper.game, ConnectFour) else 'Type for example f4 to place a stone on f4: '
                command = input(prompt)

        else:
            action = getMuZeroAction(player_ai, network, config, wrapper)

            #execute selected action
            wrapper.performAction(action)

    print(wrapper.game)

def selectGame(torch_device):
    selection = None
    while selection not in ('1', '2'):
        selection = input('Games:\n 1 - Othello\n 2 - Connect Four\n')
    if selection == '2':
        config = MuZeroConfig(max_moves=42, board_rows=6, board_cols=7,
                              action_space_size=7, td_steps=42,
                              torch_device=torch_device, data_dir='Data/ConnectFour')
        return ConnectFour, config
    return Othello, MuZeroConfig(torch_device=torch_device)

if __name__ == '__main__':
    if(cuda.is_available()):
        print('utilizing GPU CUDA operations')
        torch_device = 'cuda'
    else:
        print('CUDA not available')
        torch_device = 'cpu'

    option = None
    while option not in [str(i) for i in range(1, 5)]:
        option = input('Options:\n 1 - play without MuZero\n 2 - Play against MuZero\n 3 - Train MuZero\n 4 - Play against random\n')

    option = int(option)
    storage = SharedStorage()

    game, config = selectGame(torch_device)
    pathlibPath(config.data_dir).mkdir(parents=True, exist_ok=True)

    if option == 1:
        wrapper = MuZeroGameWrapper(game, config)
        while not wrapper.gameOver():
            print(wrapper.game)
            prompt = 'Enter a column from 1 to 7: ' if game is ConnectFour else 'Type for example f4 to place a stone on f4: '
            command = input(prompt)
            while not wrapper.humanInput(command, wrapper.currentPlayer()):
                command = input(prompt)
        print(wrapper.game)

    elif option == 2:
        networks = [name for name in listdir(config.data_dir) if name.isdigit()]
        if(len(networks) != 0):
            file = '-1'
            while file not in networks + ['-1']:
                print(f'Available networks: {", ".join(networks)}')
                file = input('Enter name of network to import, -1 for latest ')

            colour = 1 #let player play black

            steps, network, _, _ = loadNetwork(config, file if file != "-1" else None)

            humanVsMuZero(colour, network, config, game)

    elif option == 3:
        #load latest saved network
        steps, network, optimizer, game_history = loadNetwork(config)

        if(type(steps) == int):
            print(f'{currentTime()} loading network {config.data_dir}/{steps}')
            storage.save_network(steps, network)

        muzero(config, game, optimizer, network, storage, game_history)

    elif option == 4:
        networks = [name for name in listdir(config.data_dir) if name.isdigit()]
        if(len(networks) != 0):
            file = '-1'
            while file not in networks + ['-1']:
                print(f'Available networks: {", ".join(networks)}')
                file = input('Enter name of network to import, -1 for latest ')

            colour = 1 #muzero plays black
            
            steps, network, _, _ = loadNetwork(config, file if file != "-1" else None)
            victories = {1:0, 0:0, -1:0}
            num_games = 100
            for i in range(1, num_games + 1):
                print(f'game {i} of {num_games}')
                winner = randomvsMuzero(Player(colour), Player(-colour), network, config, game)

                victories[winner] += 1

                print(f'MuZero won {victories[1]}/{i}, draws: {victories[0]}/{i}')
