from numpy import zeros, bool_

from typing import List
from Player import Player
from MuZeroConfig import MuZeroConfig

class Action(object):

  def __init__(self, index: int, player: Player, coordinates: List[int]):
    self.index = index
    self.player = player
    
    self.coordinates = coordinates

  def representation(self, rows: int, columns: int = None):
    columns = rows if columns is None else columns
    representation = zeros((2, rows, columns), dtype = bool_)
    representation[0 if self.player.player == -1 else 1, self.coordinates[1], self.coordinates[0]] = 1
    return representation

  def __hash__(self):
    return self.index

  def __eq__(self, other):
    return self.index == other.index

  def __gt__(self, other):
    return self.index > other.index


class ActionHistory(object):
  def __init__(self, history: List[Action] = None, action_space_size: int = 60):
    self.history = history if history is not None else []
    self.action_space_size = action_space_size

  def clone(self):
    return ActionHistory(list(self.history), self.action_space_size)

  def add_action(self, action: Action):
    self.history.append(action)

  def last_action(self) -> Action:
    return self.history[-1]

  def to_play(self) -> Player:
    return Player()
