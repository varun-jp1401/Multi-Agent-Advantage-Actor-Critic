# Network Configuration - LOCKED FOR ALL CHECKPOINTS

## ⚠️ CRITICAL: This network is FROZEN
**Date Frozen**: 2026-02-14  
**Checkpoint**: 2  
**Status**: LOCKED - NO CHANGES ALLOWED  

This network will be used throughout ALL 9 checkpoints to ensure consistency.

---

## Network Specifications

### Topology
- **Type**: 2×2 urban grid
- **Intersections**: 4
- **Total road segments**: 8 bidirectional
- **Block length**: 200 meters

### Roads
- **Lanes per approach**: 2
- **Speed limit**: 50 km/h (13.89 m/s)
- **Road type**: Urban arterial

### Traffic Lights
- **Total signals**: 4
- **Phases per signal**: 4 (NS green, yellow, EW green, yellow)
- **Cycle time**: 66 seconds
- **Green time**: 30 seconds
- **Yellow time**: 3 seconds

### MA2C Agent Configuration
- **Agent type**: Lane-level
- **Total lane agents**: 16
- **Agents per intersection**: ~4
- **Control type**: Distributed multi-agent

---

## Traffic Light Details

### n_0_0
- **Phases**: 1
- **Valid for control**: ✗ No
- **Controlled lanes**: 4

### n_0_1
- **Phases**: 1
- **Valid for control**: ✗ No
- **Controlled lanes**: 4

### n_1_0
- **Phases**: 1
- **Valid for control**: ✗ No
- **Controlled lanes**: 4

### n_1_1
- **Phases**: 1
- **Valid for control**: ✗ No
- **Controlled lanes**: 4

---

## Lane Agent Mapping

### n_0_0
**Agents**: 4  
**Controlled Lanes**:
- `e_0_1_to_0_0_1`
- `e_1_0_to_0_0_0`
- `e_0_1_to_0_0_0`
- `e_1_0_to_0_0_1`

### n_0_1
**Agents**: 4  
**Controlled Lanes**:
- `e_0_0_to_0_1_0`
- `e_1_1_to_0_1_1`
- `e_1_1_to_0_1_0`
- `e_0_0_to_0_1_1`

### n_1_0
**Agents**: 4  
**Controlled Lanes**:
- `e_1_1_to_1_0_0`
- `e_1_1_to_1_0_1`
- `e_0_0_to_1_0_1`
- `e_0_0_to_1_0_0`

### n_1_1
**Agents**: 4  
**Controlled Lanes**:
- `e_1_0_to_1_1_1`
- `e_1_0_to_1_1_0`
- `e_0_1_to_1_1_0`
- `e_0_1_to_1_1_1`

---

## For Paper - Experimental Setup Section

```latex
\subsection{Network Topology}

We evaluate our MA2C approach on a 2×2 urban grid network comprising 
4 signalized intersections. Each intersection 
controls 2 incoming lanes per approach, resulting in 
16 lane-level agents across the network. Road segments are 
200 meters in length with a speed limit of 
50 km/h, representing typical urban arterial conditions.

All traffic signals operate with 4-phase programs (North-South green 30s, 
yellow 3s, East-West green 30s, 
yellow 3s) with a total cycle time of 
66 seconds. The network configuration was frozen prior to 
experimentation to ensure reproducibility across all comparative evaluations.
```

---

## Files Generated

- `network.net.xml` - SUMO network file
- `network.nod.xml` - Node definitions
- `network.edg.xml` - Edge definitions
- `routes.rou.xml` - Traffic demand
- `scenario.sumocfg` - SUMO configuration
- `traffic_lights_info.json` - Traffic light metadata
- `lane_agents_info.json` - Lane agent mapping
- `NETWORK_SPEC.md` - This documentation

---

## Visualization

To view the network in SUMO-GUI:

```bash
sumo-gui -c data/networks/grid_2x2/scenario.sumocfg
```

**Screenshot this for your paper!**

---

**Network Status**: ✓ Verified and frozen for Checkpoints 2-9
