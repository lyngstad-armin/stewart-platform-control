# Stewart Platform Control System

## Modes of Operation

```mermaid
flowchart LR
Platform --- App

App --- Timeline & Space & Waves

Timeline --- Construct & Live-view

Space --- Spacemouse

Waves --- JONSWAP
```

## Timeline

```mermaid
flowchart LR
TG["Trajectory Generation"]
IK["Inverse Kinematics"]
MA["Multiaxis Trajectories"]
CMD["Command"]
R["Rotations"]

subgraph Geometry
    direction LR
    IK
    R
end

subgraph Planning
    direction LR
    MA
    TG
end

subgraph Execution
    CMD
end

Geometry --> Planning --> Execution
```
