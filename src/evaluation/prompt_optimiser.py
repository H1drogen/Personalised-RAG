"""Iteratively improve a prompt using DeepEval metrics."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Callable, Iterable, Mapping, Sequence

from deepeval.prompt import Prompt
from deepeval.test_case import LLMTestCase


def prompt_optimiser()
