"""Cameras: the part that turns a picture stream into shots in the venue's games.

feeds.py   where detections come from (a recording being detected live, or a cache of detections)
apply.py   a finished shot -> the table's game (or a practice shot), the database and the screens
worker.py  one thread per table running the pipeline, and the registry the API starts and stops them with
"""
