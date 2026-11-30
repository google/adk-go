# Unreleased Changes

## Features & Additions

- **llmagent:** Adds single-turn tool delegation support in `agent/llmagent` for non-LLM sub-agents marked as single-turn, wrapping them in a delegation tool and omitting them from transfer targets while leaving unmarked non-LLM sub-agents as transfer targets.
