import os

# the tests use the model that comes with the repository, even when a larger one was built on this computer
os.environ["VOICECHECK_MODEL"] = "compact"
