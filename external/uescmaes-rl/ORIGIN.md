# Origin and scope

Prepared for Antonio Bolufé-Röhler on 2026-09-19 as an independent TensorFlow-only
project. The optimizer and research framework originate from
`Bolufe-Rohler/uescmaes-rl`, revision
`c8cdb8c6b5400e439794b910572ed00daa4bfc64`, plus the TensorFlow work completed in
this conversation. This attribution records origin; this project is not a
branch or a history-preserving clone of that repository.

The original repository was not deleted or modified during this packaging
step. No old Git objects, virtual environment, credentials, legacy checkpoint,
or prior RL smoke-test result is included. Non-learning optimizer studies and
methodological notes are retained as historical research records.

TensorFlow has its own initialization and random streams. Results from another
framework are not interchangeable with new training results. Keras Adam uses
its documented epsilon-hat convention, with epsilon 1e-5 here. Use fresh runs
and keep the environment lock with their results.
