#!/bin/sh
source `which virtualenvwrapper.sh`
workon object_tracking_v2
python main.py
deactivate
