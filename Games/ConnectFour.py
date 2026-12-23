from typing import List, Optional


class ConnectFour:
    def __init__(self, rows: int = 6, columns: int = 7, connect: int = 4):
        if rows < connect or columns < connect or connect < 2:
            raise ValueError('Board dimensions must be at least the connect length')

        self.rows = rows
        self.columns = columns
        self.connect = connect
        self.current_player = 1
        self.winner = None
        self.board = [[0 for _ in range(columns)] for _ in range(rows)]

    def landingRow(self, column: int) -> Optional[int]:
        if not 0 <= column < self.columns:
            return None
        for row in range(self.rows - 1, -1, -1):
            if self.board[row][column] == 0:
                return row
        return None

    def actionIndex(self, coordinates: List[int]) -> int:
        return coordinates[0]

    def legalMove(self, coordinates: List[int], player: int = None) -> bool:
        if len(coordinates) != 2 or self.winner is not None:
            return False
        column, row = coordinates
        return self.landingRow(column) == row

    def validMoves(self, player: int = None) -> List[List[int]]:
        if self.winner is not None:
            return []
        return [[column, row] for column in range(self.columns)
                if (row := self.landingRow(column)) is not None]

    def makeMove(self, coordinates: List[int], player: int = None) -> int:
        player = self.current_player if player is None else player
        if player != self.current_player or not self.legalMove(coordinates, player):
            raise ValueError('Illegal Connect Four move')

        column, row = coordinates
        self.board[row][column] = player

        if self._hasWon(column, row, player):
            self.winner = player
            return 1
        if all(self.board[0][column] != 0 for column in range(self.columns)):
            self.winner = 0
            self.current_player = 0
            return 0

        self.current_player = -player
        return 0

    def parseMove(self, move: str) -> Optional[List[int]]:
        token = move.strip().lower()
        if len(token) != 1:
            return None
        if '1' <= token <= '9':
            column = int(token) - 1
        elif 'a' <= token <= 'z':
            column = ord(token) - ord('a')
        else:
            return None
        row = self.landingRow(column)
        return [column, row] if row is not None else None

    def _hasWon(self, column: int, row: int, player: int) -> bool:
        for delta_column, delta_row in ((1, 0), (0, 1), (1, 1), (1, -1)):
            count = 1
            for direction in (-1, 1):
                next_column = column + direction * delta_column
                next_row = row + direction * delta_row
                while (0 <= next_column < self.columns and
                       0 <= next_row < self.rows and
                       self.board[next_row][next_column] == player):
                    count += 1
                    next_column += direction * delta_column
                    next_row += direction * delta_row
            if count >= self.connect:
                return True
        return False

    def __repr__(self) -> str:
        symbols = {-1: 'O', 0: '.', 1: 'X'}
        board = '\n'.join('|' + '|'.join(symbols[cell] for cell in row) + '|'
                          for row in self.board)
        columns = ' ' + ' '.join(str(column + 1) for column in range(self.columns))
        state = f'Winner: {self.winner}' if self.winner is not None else f'Current player: {symbols[self.current_player]}'
        return f'{board}\n{columns}\n{state}'


def _play_columns(game: ConnectFour, columns: List[int]) -> int:
    reward = 0
    for column in columns:
        row = game.landingRow(column)
        assert row is not None
        reward = game.makeMove([column, row])
        if game.winner is not None:
            break
    return reward


def _test():
    game = ConnectFour()
    assert game.validMoves() == [[column, 5] for column in range(7)]
    assert game.actionIndex([4, 5]) == 4
    assert not game.legalMove([0, 4])
    assert not game.legalMove([7, 5])
    assert game.parseMove('7') == [6, 5]
    assert game.parseMove('g') == [6, 5]
    assert game.parseMove('8') is None

    game = ConnectFour()
    assert _play_columns(game, [0, 1, 0, 1, 0, 1, 0]) == 1
    assert game.winner == 1
    assert game.validMoves() == []

    game = ConnectFour()
    assert _play_columns(game, [0, 0, 1, 1, 2, 2, 3]) == 1
    assert game.winner == 1

    game = ConnectFour()
    assert _play_columns(game, [0, 1, 1, 2, 2, 3, 2, 3, 3, 5, 3]) == 1
    assert game.winner == 1

    game = ConnectFour()
    assert _play_columns(game, [6, 5, 5, 4, 4, 3, 4, 3, 3, 1, 3]) == 1
    assert game.winner == 1

    game = ConnectFour()
    game.board = [[1 if (row + 2 * column) % 4 < 2 else -1
                   for column in range(game.columns)] for row in range(game.rows)]
    game.board[5][6] = 0
    game.current_player = 1
    assert game.makeMove([6, 5]) == 0
    assert game.winner == 0
    assert game.validMoves() == []

    game = ConnectFour()
    for row in range(game.rows):
        game.board[row][0] = 1 if row % 2 else -1
    assert game.landingRow(0) is None
    assert game.parseMove('1') is None
    try:
        game.makeMove([0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError('A move in a full column must fail')


if __name__ == '__main__':
    _test()
