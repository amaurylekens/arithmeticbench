from __future__ import annotations

from typing import Any, Dict, Optional, Sequence
from dataclasses import dataclass
import argparse
import sys
import re

from providers import LangChainProvider, Provider, ProviderError

from pyarithmeticlib.expression import Addition, Multiplication, Substraction
from pyarithmeticlib.generator import ExpressionGenerator

INTEGER_PATTERN = re.compile(r"-?\d+")
THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


@dataclass
class CaseResult:
    expression: str
    truth: int
    prediction: Optional[int]
    raw_response: str

    @property
    def is_correct(self) -> bool:
        return self.prediction == self.truth


@dataclass
class StepResult:
    step_index: int
    expression_length: int
    max_depth: int
    max_value: int
    samples: int
    correct: int
    accuracy: float
    cases: Sequence[CaseResult]


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> sections emitted by some providers."""
    return THINK_BLOCK_PATTERN.sub(" ", text)


def extract_first_integer(text: str) -> Optional[int]:
    sanitized = _strip_think_blocks(text)
    match = INTEGER_PATTERN.search(sanitized)
    if not match:
        return None
    try:
        return int(match.group())
    except ValueError:
        return None


def build_generator(
    step_index: int,
    *,
    seed: Optional[int],
    start_length: int,
) -> tuple[ExpressionGenerator, int, int]:
    expression_length = start_length + step_index
    max_depth = 0
    max_value = 10 
    generator = ExpressionGenerator(
        max_depth=max_depth,
        min_length=expression_length,
        max_length=expression_length,
        min_value=0,
        max_value=max_value,
        min_n_operands=1,
        max_n_operands=1,
        allowed_operations={Addition, Substraction, Multiplication},
        seed=(seed + step_index) if seed is not None else None,
    )
    return generator, max_depth, max_value


def run_step(
    step_index: int,
    *,
    provider: Provider,
    seed: Optional[int],
    start_length: int,
    samples: int,
    temperature: Optional[float],
    verbose: bool,
) -> StepResult:
    generator, max_depth, max_value = build_generator(
        step_index, seed=seed, start_length=start_length
    )
    expressions = list(generator.yield_expressions(samples))
    cases: list[CaseResult] = []
    for expression in expressions:
        expr_str = str(expression)
        truth = expression.evaluate()
        prompt = (
            "You are an expert mathematician. Compute the given arithmetic "
            "expression accurately and respond with the result as a single "
            "integer. Do not include explanations or additional text.\n\n"
            f"Expression: {expr_str}\n\nResult:"
        )
        response_text, _ = provider.generate(
            prompt,
            temperature=temperature,
        )
        prediction = extract_first_integer(response_text)
        case = CaseResult(
            expression=expr_str,
            truth=truth,
            prediction=prediction,
            raw_response=response_text.strip(),
        )
        cases.append(case)
        if verbose:
            status = "OK" if case.is_correct else "X"
            print(
                f"[step {step_index}] {expr_str} = {truth} | "
                f"model -> {case.raw_response!r} | parsed={prediction} {status}"
            )
    correct = sum(1 for case in cases if case.is_correct)
    accuracy = correct / samples if samples else 0.0
    return StepResult(
        step_index=step_index,
        expression_length=start_length + step_index,
        max_depth=max_depth,
        max_value=max_value,
        samples=samples,
        correct=correct,
        accuracy=accuracy,
        cases=cases,
    )


def run_benchmark(
    provider: Provider,
    *,
    seed: Optional[int],
    start_length: int,
    samples: int,
    max_steps: Optional[int],
    temperature: Optional[float],
    verbose: bool,
) -> list[StepResult]:
    results: list[StepResult] = []
    step_index = 0
    while True:
        if max_steps is not None and step_index >= max_steps:
            break
        step_result = run_step(
            step_index,
            provider=provider,
            seed=seed,
            start_length=start_length,
            samples=samples,
            temperature=temperature,
            verbose=verbose,
        )
        results.append(step_result)
        if step_result.accuracy == 0.0:
            break
        step_index += 1
    return results


def _print_step_details(step: StepResult) -> None:
    print()
    print(f"Step {step.step_index} examples:")
    header = f"{'Expression':<40} {'Truth':>8} {'Prediction':>12} {'Status':>8}"
    print(header)
    print('-' * len(header))
    for case in step.cases:
        status = 'OK' if case.is_correct else 'X'
        expr = case.expression
        if len(expr) > 38:
            expr = expr[:35] + '...'
        prediction = '' if case.prediction is None else str(case.prediction)
        print(f"{expr:<40} {case.truth:>8} {prediction:>12} {status:>8}")
    print()


def print_summary(results: Sequence[StepResult], *, show_examples: bool) -> None:
    if not results:
        print("No benchmark data collected.")
        return
    header = (
        f"{'Step':>4}  {'Len':>3}  {'Depth':>5}  {'MaxVal':>6}  "
        f"{'Samples':>7}  {'Correct':>7}  {'Accuracy':>9}"
    )
    print(header)
    print('-' * len(header))
    for result in results:
        accuracy_pct = f"{result.accuracy * 100:6.2f}%"
        print(
            f"{result.step_index:>4}  {result.expression_length:>3}  "
            f"{result.max_depth:>5}  {result.max_value:>6}  "
            f"{result.samples:>7}  {result.correct:>7}  {accuracy_pct:>9}"
        )
    if show_examples:
        for result in results:
            _print_step_details(result)
    total_samples = sum(r.samples for r in results)
    total_correct = sum(r.correct for r in results)
    weighted_accuracy = (
        total_correct / total_samples if total_samples else 0.0
    )
    general_score = (
        sum(r.accuracy for r in results) / len(results) if results else 0.0
    )
    print()
    print(f"Weighted accuracy (all steps): {weighted_accuracy * 100:.2f}%")
    print(f"General score (mean accuracy): {general_score * 100:.2f}%")


def parse_provider_options(values: Sequence[str]) -> Dict[str, Any]:
    options: Dict[str, Any] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(
                f"Provider option '{raw}' must follow the KEY=VALUE pattern"
            )
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("Provider option keys cannot be empty")
        options[key] = _coerce_option_value(value.strip())
    return options


def _coerce_option_value(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark an LLM provider on arithmetic expressions generated by "
            "pyarithmeticlib until the model reaches zero accuracy."
        )
    )
    parser.add_argument(
        "--provider",
        default="ollama",
        help="LLM provider understood by LangChain's init_chat_model",
    )
    parser.add_argument(
        "--model",
        default="llama3",
        help="Model identifier to request from the provider",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Endpoint for the provider (for example http://localhost:11434)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for providers that require authentication",
    )
    parser.add_argument(
        "--provider-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Additional option forwarded to init_chat_model. Repeat for "
            "multiple values."
        ),
    )
    parser.add_argument(
        "--samples-per-step",
        type=int,
        default=5,
        help="Number of expressions to evaluate at each difficulty step",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on the number of difficulty steps to evaluate",
    )
    parser.add_argument(
        "--start-length",
        type=int,
        default=2,
        help="Expression length to use for the first difficulty step",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for deterministic expression generation",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Client timeout forwarded to the provider when supported",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional temperature override passed to the provider",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-expression results",
    )
    parser.add_argument(
        "--show-examples",
        action="store_true",
        help="Display each generated expression with its ground truth and model prediction in the summary",
    )
    args = parser.parse_args(argv)
    if args.samples_per_step <= 0:
        parser.error("--samples-per-step must be positive")
    if args.start_length < 2:
        parser.error("--start-length must be at least 2")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive when provided")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive when provided")
    return args


def create_provider(args: argparse.Namespace) -> Provider:
    try:
        extra_options = parse_provider_options(args.provider_option)
    except ValueError as exc:
        raise ProviderError(str(exc)) from exc
    return LangChainProvider(
        provider_name=args.provider,
        model_name=args.model,
        host=args.host,
        api_key=args.api_key,
        default_temperature=args.temperature,
        timeout=args.timeout,
        extra_options=extra_options,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        provider = create_provider(args)
        results = run_benchmark(
            provider,
            seed=args.seed,
            start_length=args.start_length,
            samples=args.samples_per_step,
            max_steps=args.max_steps,
            temperature=args.temperature,
            verbose=args.verbose,
        )
    except ProviderError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print_summary(results, show_examples=args.show_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
