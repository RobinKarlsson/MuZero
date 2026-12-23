#python 3.8

from typing import List
from numpy import zeros, stack, array, float32
from numpy import bool_
from string import ascii_lowercase
from re import match

from MuZeroConfig import MuZeroConfig
from Action import Action, ActionHistory
from Player import Player
from Node import Node

class MuZeroGameWrapper(object):
    def __init__(self, game, config: MuZeroConfig, action_history: ActionHistory = None):
        self.game_object = game
        self.game = game()
        self.config = config
        self.action_history = action_history if action_history else ActionHistory()
        self.state_history = [self.getGameState()]
        self.player_history = [self.game.current_player]
        self.moves = 0
        self.rewards = []
        self.root_node_values = []
        self.subnode_visits = []

    #true if gameover, otherwise false
    def gameOver(self) -> bool:
        return False if self.game.winner == None else True

    #get player object of current player
    def currentPlayer(self) -> Player:
        return Player(self.game.current_player)

    #Transorm a string input into coorinates and perform indicated move
    #in:    string representation of move (for example a1 for coordinates [0,0])
    #       player object performing move
    #out:   true if move was performed, else false
    def humanInput(self, s: str, player: Player) -> bool:
        if hasattr(self.game, 'parseMove'):
            coordinates = self.game.parseMove(s)
            if coordinates is None:
                return False
            action = Action(self.actionIndex(coordinates), player, coordinates)
            self.performAction(action)
            return True

        #map input string to x,y coordinates
        pattern = r'([a-{}])([0-9]+)(F?)'.format(ascii_lowercase[self.config.board_cols - 1])
        validinput = match(pattern, s.strip())

        if(validinput):
            y = int(validinput.group(2)) - 1
            x = ascii_lowercase.index(validinput.group(1))

            if(x < 0 or y < 0 or x >= self.config.board_cols or y >= self.config.board_rows):
                return False
        else:
            return False

        #execute move iff legal
        if(self.game.legalMove([x, y], self.game.current_player)):
            action = Action(self.actionIndex([x, y]), player, [x, y])
            self.performAction(action)
            return True
        return False

    #Perform an action agains the game environment
    #in:    Action object
    #out:   Player object that moved
    def performAction(self, action: Action) -> Player:
        self.action_history.add_action(action)

        #reward from performed action. In games like Othello this is 0 until a player has won
        reward = self.game.makeMove(action.coordinates, action.player.player)

        self.rewards.append(reward)
        self.state_history.append(self.getGameState())
        self.player_history.append(self.game.current_player)
        self.moves += 1
        return action.player

    #return list of coordinates for legal moves
    def legalMoves(self, player: Player) -> List[int]:
        return self.game.validMoves(player.player)

    def actionIndex(self, coordinates: List[int]) -> int:
        if hasattr(self.game, 'actionIndex'):
            return self.game.actionIndex(coordinates)
        return coordinates[1] * self.config.board_cols + coordinates[0]

    #representation of current gamestate
    def getGameState(self) -> array:
        board = array(self.game.board)
        if board.shape != (self.config.board_rows, self.config.board_cols):
            raise ValueError(f'Game board shape {board.shape} does not match configured shape {(self.config.board_rows, self.config.board_cols)}')
        return stack((board == -1, board == 1), axis = 0).astype(bool_)

    #image of game
    def getImage(self, idx: int) -> array:
        image = zeros((self.config.consider_backward_states * 2 + 1, self.config.board_rows, self.config.board_cols), bool_)

        for i in range(min(idx, self.config.consider_backward_states)):
            image[(self.config.consider_backward_states - i - 1) * 2:
                  (self.config.consider_backward_states - i) * 2
                  ] = self.state_history[idx - i]

        image[-1] = 0 if self.player_history[idx] == -1 else (1 if self.player_history[idx] == 1 else 0)

        return image.astype(float32)

    #save search statistics
    def saveStats(self, node: Node):
        self.root_node_values.append(node.value())
        sum_visits = sum(subnode.visit_count for _, subnode in node.children)
        stats = [0.] * self.config.action_space_size
        if sum_visits:
            for action, subnode in node.children:
                stats[action.index] = subnode.visit_count / sum_visits

        self.subnode_visits.append(stats)

    def getTargets(self, state_index: int, num_unroll_steps: int, td_steps: int, to_play: Player):
        targets = []

        for current_index in range(state_index, state_index + num_unroll_steps + 1):
            bootstrap_index = current_index + td_steps

            player = self.player_history[current_index]
            if bootstrap_index < len(self.root_node_values):
                bootstrap_player = self.player_history[bootstrap_index]
                player_sign = 1 if bootstrap_player == player else -1
                value = self.root_node_values[bootstrap_index] * player_sign * self.config.discount ** td_steps
            else:
                value = 0
            for i, reward in enumerate(self.rewards[current_index: bootstrap_index]):
                action_player = self.action_history.history[current_index + i].player.player
                player_sign = 1 if action_player == player else -1
                value += reward * player_sign * self.config.discount ** i

            if(current_index < len(self.root_node_values)):
                targets.append((value, self.rewards[current_index], self.subnode_visits[current_index]))
            else:
                targets.append((0, 0, []))

        return targets


def _test():
    from Games.NInRow import NInRow
    from Games.ConnectFour import ConnectFour
    config = MuZeroConfig(max_moves = 3**2, window_size = 30, num_simulations = 30, action_space_size = 3**2, board_gridsize = 3, td_steps = 3*3)

    w1 = MuZeroGameWrapper(NInRow, config)

    a1 = Action(0, w1.currentPlayer(), [1,1])
    w1.performAction(a1)
    assert w1.action_history.history[-1].coordinates == [1,1]

    config = MuZeroConfig(max_moves=42, board_rows=6, board_cols=7,
                          action_space_size=7, td_steps=42)
    w2 = MuZeroGameWrapper(ConnectFour, config)
    assert w2.getImage(0).shape == (9, 6, 7)
    coordinates = w2.legalMoves(w2.currentPlayer())[3]
    action = Action(w2.actionIndex(coordinates), w2.currentPlayer(), coordinates)
    w2.performAction(action)
    assert action.index == 3
    assert w2.state_history[-1][1, 5, 3]
    assert w2.getImage(1).shape == (9, 6, 7)
    assert w2.humanInput('4', Player(-1))
    assert w2.state_history[-1][0, 4, 3]
    action_representation = action.representation(6, 7)
    assert action_representation.sum() == 1
    assert action_representation[1, 5, 3]
    root = Node(0, w2.currentPlayer())
    legal_actions = [Action(w2.actionIndex(move), root.to_play, move)
                     for move in w2.legalMoves(w2.currentPlayer())]
    root.expand(legal_actions, None, array([[1 / 7] * 7]), None)
    for index, (_, child) in enumerate(root.children):
        child.visit_count = index + 1
    w2.saveStats(root)
    assert len(w2.subnode_visits[-1]) == 7
    assert abs(sum(w2.subnode_visits[-1]) - 1) < 1e-6

    w3 = MuZeroGameWrapper(ConnectFour, config)
    for column in [0, 1, 0, 1, 0, 1, 0]:
        w3.root_node_values.append(0)
        w3.subnode_visits.append([1 / 7] * 7)
        move = w3.legalMoves(w3.currentPlayer())[column]
        w3.performAction(Action(w3.actionIndex(move), w3.currentPlayer(), move))
    assert abs(w3.getTargets(0, 0, 42, Player(1))[0][0] - config.discount ** 6) < 1e-6
    assert abs(w3.getTargets(1, 0, 42, Player(-1))[0][0] + config.discount ** 5) < 1e-6

    w4 = MuZeroGameWrapper(ConnectFour, config)
    for column in [1, 0, 1, 0, 2, 0, 2, 0]:
        w4.root_node_values.append(0)
        w4.subnode_visits.append([1 / 7] * 7)
        move = w4.legalMoves(w4.currentPlayer())[column]
        w4.performAction(Action(w4.actionIndex(move), w4.currentPlayer(), move))
    assert w4.game.winner == -1
    assert abs(w4.getTargets(0, 0, 42, Player(1))[0][0] + config.discount ** 7) < 1e-6
    assert abs(w4.getTargets(1, 0, 42, Player(-1))[0][0] - config.discount ** 6) < 1e-6


if __name__ == '__main__':
    _test()
