## What is this repository?

This repository contains the submission code to a CT foundation model challenge: "CVPR 2026: Foundation Models for General CT Image Diagnosis, https://www.codabench.org/competitions/12650/". The objective of the challenge is to pretrain foundation models for CT and evaluate them through linear probing on the frozen features. Our solution revolves around the distillation of the embeddings of one FM (SPECTRE) into two intermediate VLA heads which receive input from another FM (TAP-CT). 

## Code style

- OOP first, always
- Composition over inheritance
- Keep things modular with design patterns, i.e. strategy pattern, adapters, etc.
- KISS, no repetition
- Minimal usage of comments
- Unit tests should be in arrange, act, assert format
- Unit tests should only test single separate functionalities
- Unit tests should be created alongside implementations
- Unit tests should be ran to verify that created implementations are correct

## Code style - Python Specific

- Always type input and output parameters of functions and methods
- Always create a docstring for methods, google style, keep them minimal

## Project specifics & build

- Always use virtual environment in .venv
- Never update packages without asking
- Type check with astral's ty (ty check with venv activated)
- Lint with astral's ruff