# Pacman CTF agents

## 1. State / observation representation

- Convention: blue = 0, red = 1
- Joint observation for both agents of my team (agent 0, agent 1)
- NN output covers both agents (TBD, e.g. one state value + one action distribution per agent)
- Channels, each H x W (order to be grouped later; same network for red and blue):
  1. Team color: all 0 if blue, all 1 if red
  2. Walls
  3. Food my team tries to eat
  4. Food opponents try to eat
  5. Capsules we try to eat
  6. Capsules they try to eat
  7. Agent 0 position
  8. Agent 1 position
  9. Enemy positions if visible, else 0
  10. Score: all my team's score / F (negative if losing), F = total food
  11. Time left: all timeleft / max time
  12. is_pacman: 4 channels (agent 0, agent 1, opponent 1, opponent 2)
  13. Scared timer, normalized: 4 channels
  14. Num carrying, normalized: 4 channels
  15. Num returned, normalized: 4 channels
  16. Role, one-hot over 5 roles: 10 channels (5 agent 0, 5 agent 1)
  17. Play area: 1 inside current map, 0 in padding
  18. Previous agent's action, one-hot: 5 channels (all 0 for agent 0; agent 0's action for agent 1)
- Total: 43 channels
- All maps padded to max size (46 x 25, jumbo); padded cells marked as walls
