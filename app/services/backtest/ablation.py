from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, ConfigDict

from app.schemas.backtest import (
    BacktestMetricsSummary,
    BacktestStrategyConfig,
    SimulatedTrade,
)
from app.services.backtest.config import BACKTEST_ENGINE_VERSION
from app.services.backtest.data_loader import BacktestDataset
from app.services.backtest.simulator import run_walk_forward_simulation


class Ablation312Arm(BaseModel):
    """Single walk-forward ablation arm result for Issue #312."""

    model_config = ConfigDict(frozen=True)

    name: str
    slot_ranking: str
    critic_haircut_ablation_mode: str
    strategy_config: BacktestStrategyConfig
    metrics: BacktestMetricsSummary
    trades: list[SimulatedTrade]
    haircutted_trades: int = 0


class Ablation312Report(BaseModel):
    """Comparison across #312 ranking and graded Critic haircut ablation arms."""

    model_config = ConfigDict(frozen=True)

    start_date: date
    as_of_date: date
    baseline: Ablation312Arm
    cross_sectional_rs: Ablation312Arm
    cross_sectional_rs_with_haircut: Ablation312Arm
    rs_vs_baseline_net_return_delta_pct: Decimal
    rs_vs_baseline_expectancy_r_delta: Optional[Decimal] = None
    rs_vs_baseline_sharpe_delta: Optional[Decimal] = None
    haircut_vs_rs_net_return_delta_pct: Decimal
    haircut_vs_rs_max_drawdown_delta_eur: Decimal
    haircut_vs_rs_expectancy_r_delta: Optional[Decimal] = None
    haircut_vs_rs_sharpe_delta: Optional[Decimal] = None

    @property
    def arms(self) -> tuple[Ablation312Arm, Ablation312Arm, Ablation312Arm]:
        """Return all three ablation arms in canonical evaluation order."""
        return (
            self.baseline,
            self.cross_sectional_rs,
            self.cross_sectional_rs_with_haircut,
        )

    def to_markdown(self) -> str:
        """Render a concise markdown comparison table across the three ablation arms."""
        lines = [
            f"### #309/#312 Walk-Forward Ablation ({self.start_date.isoformat()} -> {self.as_of_date.isoformat()})",
            "",
            (
                "| Arm | Slot Ranking | Haircut Mode | Trades | Haircutted | "
                "Net Return % | Expectancy (R) | Sharpe | Max DD (EUR) | DD Cap Exceeded |"
            ),
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for arm in self.arms:
            metrics = arm.metrics
            exp_str = f"{metrics.expectancy_r:.4f}" if metrics.expectancy_r is not None else "n/a"
            sharpe_str = f"{metrics.sharpe_ratio:.4f}" if metrics.sharpe_ratio is not None else "n/a"
            lines.append(
                f"| {arm.name} | `{arm.slot_ranking}` | `{arm.critic_haircut_ablation_mode}` | "
                f"{metrics.total_trades} | {arm.haircutted_trades} | "
                f"{metrics.net_return_after_costs_pct:.4f}% | {exp_str} | {sharpe_str} | "
                f"{metrics.max_drawdown_eur:.2f} | {'yes' if metrics.exceeded_drawdown_cap else 'no'} |"
            )
        return "\n".join(lines)


def run_312_ablation(
    dataset: BacktestDataset,
    base_config: Optional[BacktestStrategyConfig] = None,
    *,
    engine_version: str = BACKTEST_ENGINE_VERSION,
) -> Ablation312Report:
    """Run the three-arm #309 walk-forward ablation for Issue #312."""
    resolved_base = base_config or BacktestStrategyConfig()

    baseline_cfg = resolved_base.model_copy(
        update={
            "slot_ranking": "confidence_desc",
            "critic_haircut_ablation_mode": "off",
        }
    )
    rs_cfg = resolved_base.model_copy(
        update={
            "slot_ranking": "cross_sectional_rs",
            "critic_haircut_ablation_mode": "off",
        }
    )
    rs_haircut_cfg = resolved_base.model_copy(
        update={
            "slot_ranking": "cross_sectional_rs",
            "critic_haircut_ablation_mode": "soft_penalty_by_score",
        }
    )

    baseline_arm = _run_arm(
        name="baseline",
        dataset=dataset,
        config=baseline_cfg,
        engine_version=engine_version,
    )
    rs_arm = _run_arm(
        name="cross_sectional_rs",
        dataset=dataset,
        config=rs_cfg,
        engine_version=engine_version,
    )
    rs_haircut_arm = _run_arm(
        name="cross_sectional_rs_with_haircut",
        dataset=dataset,
        config=rs_haircut_cfg,
        engine_version=engine_version,
    )

    return Ablation312Report(
        start_date=dataset.start_date,
        as_of_date=dataset.as_of_date,
        baseline=baseline_arm,
        cross_sectional_rs=rs_arm,
        cross_sectional_rs_with_haircut=rs_haircut_arm,
        rs_vs_baseline_net_return_delta_pct=(
            rs_arm.metrics.net_return_after_costs_pct
            - baseline_arm.metrics.net_return_after_costs_pct
        ),
        rs_vs_baseline_expectancy_r_delta=_optional_delta(
            rs_arm.metrics.expectancy_r,
            baseline_arm.metrics.expectancy_r,
        ),
        rs_vs_baseline_sharpe_delta=_optional_delta(
            rs_arm.metrics.sharpe_ratio,
            baseline_arm.metrics.sharpe_ratio,
        ),
        haircut_vs_rs_net_return_delta_pct=(
            rs_haircut_arm.metrics.net_return_after_costs_pct
            - rs_arm.metrics.net_return_after_costs_pct
        ),
        haircut_vs_rs_max_drawdown_delta_eur=(
            rs_haircut_arm.metrics.max_drawdown_eur
            - rs_arm.metrics.max_drawdown_eur
        ),
        haircut_vs_rs_expectancy_r_delta=_optional_delta(
            rs_haircut_arm.metrics.expectancy_r,
            rs_arm.metrics.expectancy_r,
        ),
        haircut_vs_rs_sharpe_delta=_optional_delta(
            rs_haircut_arm.metrics.sharpe_ratio,
            rs_arm.metrics.sharpe_ratio,
        ),
    )


def _run_arm(
    *,
    name: str,
    dataset: BacktestDataset,
    config: BacktestStrategyConfig,
    engine_version: str,
) -> Ablation312Arm:
    result = run_walk_forward_simulation(
        dataset,
        config,
        engine_version=engine_version,
    )
    haircutted_count = sum(
        1
        for trade in result.trades
        if trade.critic_haircut_multiplier is not None
        and trade.critic_haircut_multiplier < Decimal("1")
    )
    return Ablation312Arm(
        name=name,
        slot_ranking=config.slot_ranking,
        critic_haircut_ablation_mode=config.critic_haircut_ablation_mode,
        strategy_config=config,
        metrics=result.metrics,
        trades=result.trades,
        haircutted_trades=haircutted_count,
    )


def _optional_delta(
    current: Optional[Decimal],
    reference: Optional[Decimal],
) -> Optional[Decimal]:
    if current is None or reference is None:
        return None
    return current - reference


__all__ = [
    "Ablation312Arm",
    "Ablation312Report",
    "run_312_ablation",
]
