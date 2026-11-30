"""Who plays whom: the queue strategies (winner stays on, round robin, skill matched) and the maths of waiting times.

Everything here is pure: a strategy is given the waiting players (in the order they joined) and says whom to call for
the open seats of a table. It knows nothing about tables, tickets' status or the database; `domain/lifecycle.py` asks it
and carries the answer out.
"""
