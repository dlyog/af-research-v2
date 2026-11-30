{
  "profile": "aws-baseline",
  "controller": {
    "name": "my-laptop",
    "database": "af.db"
  },
  "default_node": "mac-m2",
  "execution_nodes": {
    "mac-m2": {
      "type": "mps",
      "subtype": "m2",
      "path": "/Users/you/autonomous-frontier",
      "activate": "source /Users/you/autonomous-frontier/.venv/bin/activate",
      "python": "python3",
      "command": "{python} {script}"
    }
  },
  "settings": {
    "TIME_BUDGET": 1800
  }
}
