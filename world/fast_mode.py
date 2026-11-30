"""
WHAT: Fast-mode execution orchestrator running a full world simulation and exporting output artifacts.
It executes the canonical world generation, planning, device schedule, episode generation, and payment pipeline.
It serializes every simulated payment event into JSON Lines format and writes a cryptographic run manifest.

WHY: Provides a deterministic, single-command harness for executing full-lifecycle simulations.
Downstream benchmark suites, evaluation pipelines, and fraud model trainers require reproducible event logs.
Emitting standard manifest records guarantees auditability, cryptographic integrity, and data provenance.

TERM: fast mode: A streamlined simulation execution pipeline running an entire world directly in memory,
      e.g. running 60 days of town transactions in under a second without real-time delays.
TERM: JSON Lines: A text format storing structured records where each line is an independent JSON object,
      e.g. appending one transaction event per line in a log file.
TERM: run manifest: A metadata document summarizing simulation configuration, entity counts, and data hashes,
      e.g. a manifest.json file recording settings and file fingerprints for reproducibility audits.
TERM: SHA-256 fingerprint: A 256-bit cryptographic hash uniquely representing the binary content of a file,
      e.g. a 64-character hex string verifying an events file has not been altered.
TERM: deterministic: A process that produces identical results given the exact same initial inputs and seed,
      e.g. generating bit-for-bit identical transaction logs on every run.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from world.background_config import read_background_realism
from world.build_world import World, build_world, world_fingerprint
from world.calendar_runner import RunResult, run_world
from world.clock import SimClock
from world.config_reader import read_world_ranges
from world.device_runtime import DeviceStamp
from world.device_schedule import draw_device_event_schedule
from world.episode_payments import plan_episode_payments
from world.episodes import Episode, draw_episode_schedule
from world.failures import PaymentEvent
from world.layers import Layer, apply_layers, describe_effective_world, read_layer
from world.world_card import build_world_card, write_world_card
from world.world_configs import WorldConfigs, read_world_configs
from world.world_plan import WorldPlan, draw_world_plan, spawn_life_streams, spawn_world_streams

if TYPE_CHECKING:
    from world.world_sizing import SizingDecision


@dataclass(frozen=True)
class FastRunSettings:
    """
    WHAT: Immutable configuration parameters required to run a full world simulation in fast mode.
    It encapsulates the random seed, citizen population, commercial shop count, simulation horizon, and dataset split.
    Downstream simulation workflows pass this structure to guarantee completely reproducible environment construction.

    WHY: Groups simulation setup parameters into a single typed dataclass to eliminate loose argument lists.
    Freezing the dataclass prevents accidental runtime modification of simulation parameters.
    It guarantees that identical settings produce bit-for-bit identical world states and event sequences.

    Args:
        seed: Master integer random seed initializing all pseudo-random number generator streams.
        n_people: Total citizen population count generated within the simulated town.
        n_shops: Total commercial shop establishments participating in the local economy.
        n_days: Simulation calendar horizon duration measured in full calendar days.
        range_name: Configuration partition name determining parameter ranges (e.g. 'training').

    Example:
        >>> from world.fast_mode import FastRunSettings
        >>> settings = FastRunSettings(seed=42, n_people=100, n_shops=10, n_days=61, range_name="training")
        >>> (settings.seed, settings.n_people, settings.range_name)
        (42, 100, 'training')
    """

    seed: int
    n_people: int
    n_shops: int
    n_days: int
    range_name: str


@dataclass(frozen=True)
class FastRunOutput:
    """
    WHAT: Immutable container aggregating all entities, schedules, and results from a fast-mode simulation run.
    It holds the generated town world, frozen world plan, payment execution result, episodes,
    and episode summary report.
    Export routines read from this structure to serialize transactions and build cryptographic manifests.

    WHY: Decouples simulation computation from disk serialization and file formatting logic.
    Retaining rich domain dataclasses in memory allows tests and benchmarks to inspect results directly.
    Freezing the container guarantees that completed run artifacts cannot be mutated after execution.

    Args:
        world: World container housing all town entities, bank accounts, and ledgers.
        plan: WorldPlan structure holding calendar dates, festival schedules, and failure dynamics.
        result: RunResult record containing chronological payment events, telemetry, and execution metrics.
        episodes: List of scheduled Episode instances drawn for ordinary citizens.
        episode_report: Summary dictionary describing episode payment planning counts and constraints.

    Example:
        >>> from world.fast_mode import FastRunOutput, FastRunSettings, run_fast_world
        >>> settings = FastRunSettings(seed=101, n_people=10, n_shops=4, n_days=61, range_name="training")
        >>> output = run_fast_world(settings)
        >>> len(output.result.events)
        499
    """

    world: World
    plan: WorldPlan
    result: RunResult
    episodes: list[Episode]
    episode_report: dict[str, Any]


def run_fast_world(
    settings: FastRunSettings, configs: WorldConfigs | None = None
) -> FastRunOutput:
    """
    WHAT: Executes a complete simulated world lifecycle according to the canonical test recipe.
    It builds entities, derives independent random streams, draws schedules, and runs payments.
    The sequence strictly preserves the deterministic order established in golden regression tests.

    WHY: Centralizes the end-to-end simulation lifecycle into a single authoritative function.
    Preventing divergent execution logic guarantees exact parity with existing golden benchmarks.
    Isolating lifecycle streams ensures future modifications cannot inadvertently disrupt random draws.

    Args:
        settings: FastRunSettings specifying seed, entity counts, horizon duration, and split.
        configs: Optional WorldConfigs instance holding customized or layered domain configuration dicts.

    Returns:
        FastRunOutput holding completed world entities, calendar plan, run results, and episode reports.

    Example:
        >>> from world.fast_mode import FastRunSettings, run_fast_world
        >>> settings = FastRunSettings(seed=101, n_people=10, n_shops=4, n_days=61, range_name="training")
        >>> output = run_fast_world(settings)
        >>> (len(output.result.events), len(output.episodes))
        (499, 0)
    """
    # 1. Build foundational town entities including banks, double-entry ledgers, shops, and citizens.
    ranges = configs.world_ranges if configs is not None else read_world_ranges()
    world = build_world(settings.seed, settings.n_people, settings.n_shops, ranges=ranges)

    # 2. Derive independent pseudo-random streams for calendar planning and dynamic transaction execution.
    plan_rng, run_rng = spawn_world_streams(settings.seed)

    # 3. Derive auxiliary pseudo-random streams for device lifecycle transitions and burst episodes.
    device_rng, episode_rng = spawn_life_streams(settings.seed)

    # 4. Construct temporal world plan with clock, festival calendar, and failure settings.
    bg_cfg = configs.background_realism if configs is not None else None
    fail_cfg = configs.failure_realism if configs is not None else None
    plan = draw_world_plan(
        plan_rng, settings.n_days, settings.range_name, background_config=bg_cfg, failure_config=fail_cfg
    )

    # 5. Read device realism parameters from config file or provided configs.
    dev_path = Path("config/device_realism.yaml")
    device_config = configs.device_realism if configs is not None else read_background_realism(dev_path)

    # 6. Pre-draw device hardware updates, replacements, and OS rollout wave schedules.
    device_events = draw_device_event_schedule(device_config, device_rng, world.people, plan.festivals, plan.n_days)

    # 7. Schedule deceptive high-velocity payment burst episodes for ordinary citizens.
    episodes = draw_episode_schedule(ranges, episode_rng, world.people, plan.n_days, range_name=settings.range_name)

    # 8. Plan concrete inbound and outbound transaction flows for each scheduled episode.
    episode_plan = plan_episode_payments(world, plan, episodes, ranges, episode_rng, range_name=settings.range_name)

    # 9. Execute all scheduled routine, merchant, and episode payments through bank ledgers.
    result = run_world(world, plan, run_rng, device_events=device_events, episode_payments=episode_plan.payments)

    # Pass back the complete assembled simulation state and execution artifacts.
    return FastRunOutput(
        world=world, plan=plan, result=result, episodes=episodes, episode_report=episode_plan.report
    )


def event_to_record(
    event: PaymentEvent,
    purpose: str,
    stamp: DeviceStamp,
    clock: SimClock,
) -> dict[str, Any]:
    """
    WHAT: Converts a simulated payment event, telemetry stamp, and purpose into a JSON-ready dictionary.
    It computes an ISO-8601 calendar timestamp from the minute offset and serializes exactly 14 field keys.
    Values are copied faithfully without type mutations, preserving null markers for missing attributes.

    WHY: Provides a normalized flat schema representation for transaction event logging.
    Eliminating timezone offsets prevents geographical or system clock ambiguity across environments.
    Standardizing field names ensures downstream fraud detection models receive consistent feature names.

    Args:
        event: PaymentEvent record containing transaction minute, accounts, amount, and status.
        purpose: Real-world semantic transaction purpose string (e.g. 'salary', 'everyday').
        stamp: DeviceStamp telemetry containing hardware fingerprint, OS version, and novelty flag.
        clock: SimClock instance translating simulation minute offsets into Gregorian calendar datetimes.

    Returns:
        Dictionary holding exactly the 14 standardized event fields required by the events-v1 format.

    Example:
        >>> from world.clock import SimClock, WORLD_START_DATE
        >>> from world.device_runtime import DeviceStamp
        >>> from world.failures import PaymentEvent
        >>> from world.fast_mode import event_to_record
        >>> clock = SimClock(WORLD_START_DATE)
        >>> ev = PaymentEvent(60, "acc_1", "acc_2", 5000, 0, 1, "success", "ok", None)
        >>> stamp = DeviceStamp("fp_abc", 3, False)
        >>> rec = event_to_record(ev, "everyday", stamp, clock)
        >>> (rec["timestamp"], rec["amount_paise"], rec["purpose"])
        ('2026-09-01T01:00:00', 5000, 'everyday')
    """
    # Map the simulated minute offset to an ISO-8601 calendar timestamp string without timezone.
    iso_timestamp = clock.to_datetime(event.minute).isoformat()

    # Assemble the flat dictionary record with exactly the 14 standardized transaction fields.
    return {
        "timestamp": iso_timestamp,
        "minute": event.minute,
        "from_account": event.from_account,
        "to_account": event.to_account,
        "amount_paise": event.amount_paise,
        "from_bank_index": event.from_bank_index,
        "to_bank_index": event.to_bank_index,
        "status": event.status,
        "reason": event.reason,
        "failure_domain": event.failure_domain,
        "purpose": purpose,
        "sender_fingerprint": stamp.fingerprint,
        "sender_os_generation": stamp.os_generation,
        "sender_is_new_device": stamp.is_new_device,
    }


def event_lines(output: FastRunOutput) -> list[str]:
    """
    WHAT: Serializes all chronological payment events from a simulation run into JSON Lines strings.
    Each event dictionary is converted with sorted keys and compact separators into a newline-terminated string.
    The order matches the exact sequence of events produced by fast mode.

    WHY: Provides a single authoritative source of serialized event lines for both file output and live mode.
    Sharing this logic guarantees that streaming live mode receives the exact same bytes as events.jsonl.
    Serializing in memory allows calculating cryptographic digests or replaying envelopes without disk I/O.

    Args:
        output: FastRunOutput container holding the simulated payment events, telemetry, and clock.

    Returns:
        List of newline-terminated JSON strings representing the standardized events-v1 records.

    Example:
        >>> from world.fast_mode import FastRunSettings, run_fast_world, event_lines
        >>> settings = FastRunSettings(seed=101, n_people=10, n_shops=4, n_days=61, range_name="training")
        >>> output = run_fast_world(settings)
        >>> lines = event_lines(output)
        >>> len(lines)
        499
        >>> lines[0][:30]
        '{"amount_paise":4844,"failure_'
    """
    # 1. Initialize container for serialized event JSON strings.
    lines: list[str] = []

    # 2. Iterate over events, semantic purposes, and device telemetry records.
    for event, purpose, stamp in zip(
        output.result.events,
        output.result.event_purposes,
        output.result.event_sender_devices,
    ):
        # Format transaction event into standard 14-field flat dictionary.
        record = event_to_record(event, purpose, stamp, output.plan.clock)
        # Format dictionary into compact sorted JSON line with newline.
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")

    # Supply ordered list of all serialized event lines.
    return lines


def write_events_file(output: FastRunOutput, path: Path) -> str:
    """
    WHAT: Writes all chronological payment events from a simulation run to a JSON Lines file.
    It serializes each event dictionary with sorted keys and compact separators into a newline-terminated line.
    After completing writing, it reads back the file bytes and calculates its SHA-256 cryptographic digest.

    WHY: Emits transaction events in a standard, stream-friendly JSON Lines representation.
    Enforcing explicit UTF-8 encoding and LF newlines ensures bit-for-bit identical outputs across OS platforms.
    Returning the SHA-256 digest allows immediate verification of file content and inclusion in the manifest.

    Args:
        output: FastRunOutput container holding the simulated payment events, telemetry, and clock.
        path: Destination filesystem Path where the events.jsonl file will be written.

    Returns:
        Hexadecimal string representing the SHA-256 cryptographic digest of the written events file.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from world.fast_mode import FastRunSettings, run_fast_world, write_events_file
        >>> settings = FastRunSettings(seed=101, n_people=10, n_shops=4, n_days=61, range_name="training")
        >>> output = run_fast_world(settings)
        >>> with tempfile.TemporaryDirectory() as tmp_dir:
        ...     digest = write_events_file(output, Path(tmp_dir) / "events.jsonl")
        >>> digest[:8]
        '3b969c22'
    """
    # Build the deterministic JSON lines for all simulated events.
    lines = event_lines(output)

    # Open destination file with explicit UTF-8 encoding and standard Unix line endings.
    with open(path, "w", encoding="utf-8", newline="\n") as events_file:
        for line in lines:
            events_file.write(line)

    # Read back raw file bytes to calculate the authoritative SHA-256 cryptographic digest.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(
    settings: FastRunSettings,
    output: FastRunOutput,
    events_sha256: str,
    layers: list[Layer] | None = None,
) -> dict[str, Any]:
    """
    WHAT: Constructs a metadata dictionary summarizing simulation parameters, counts, and cryptographic digests.
    It captures format version, generator identifier, world fingerprint, event statistics, and file checksums.
    When layers are used, it records their name and SHA-256 digest in application order under a 'layers' key.

    WHY: Documents the exact provenance, configuration settings, and output integrity of a simulation run.
    Excluding variable host properties ensures that identical seeds produce identical manifest contents.
    Recording layer digests allows layered simulation runs to be precisely audited and reproduced.

    Args:
        settings: FastRunSettings used to initialize and configure the simulation world.
        output: FastRunOutput container holding world entities, execution results, and episode reports.
        events_sha256: Hexadecimal SHA-256 digest of the associated events.jsonl file.
        layers: Optional list of applied Layer instances whose metadata is recorded in the manifest.

    Returns:
        Structured dictionary adhering strictly to the events-v1 manifest specification schema.

    Example:
        >>> from world.fast_mode import FastRunSettings, run_fast_world, build_manifest
        >>> settings = FastRunSettings(seed=101, n_people=10, n_shops=4, n_days=61, range_name="training")
        >>> output = run_fast_world(settings)
        >>> manifest = build_manifest(settings, output, "dummy_hash")
        >>> (manifest["format"], manifest["event_count"], manifest["events_file"])
        ('events-v1', 499, 'events.jsonl')
    """
    # 1. Extract root simulation clock start date formatted as an ISO-8601 string.
    clock_start_iso = output.plan.clock.to_datetime(0).isoformat()

    # 2. Calculate authoritative cryptographic fingerprint of all initialized world entities.
    world_digest = world_fingerprint(output.world)

    # 3. Assemble settings sub-dictionary for the manifest.
    settings_dict = {
        "seed": settings.seed, "n_people": settings.n_people, "n_shops": settings.n_shops,
        "n_days": settings.n_days, "range_name": settings.range_name,
    }

    # 4. Assemble manifest metadata adhering strictly to the deterministic events-v1 schema.
    doc: dict[str, Any] = {
        "format": "events-v1",
        "generator": "world.fast_mode",
        "settings": settings_dict,
        "clock_start": clock_start_iso,
        "world_fingerprint": world_digest,
        "events_file": "events.jsonl",
        "events_sha256": events_sha256,
        # A-076 (b): offline replay and fast runs never put a time limit on a model call, so every run
        # manifest says so. Without this line a replay result could be mistaken for latency evidence.
        "latency_timeout": "off (offline replay)",
        "event_count": len(output.result.events),
        "counts": output.result.counts,
        "device_counts": output.result.device_counts,
        "episode_count": len(output.episodes),
        "episode_report": output.episode_report,
    }
    if layers:
        doc["layers"] = [{"name": layer.name, "sha256": layer.sha256} for layer in layers]
    return doc


def write_world_files(
    settings: FastRunSettings,
    out_dir: Path,
    *,
    configs: WorldConfigs | None = None,
    layers: list[Layer] | None = None,
) -> Path:
    """
    WHAT: Orchestrates a fast-mode simulation run and writes both events.jsonl and manifest.json to disk.
    It verifies that the target directory is empty before executing, creating the folder if needed.
    The simulation completes entirely in memory before any data files are written to the filesystem.

    WHY: Guarantees transactional atomicity of simulation exports by preventing partial file writes.
    Refusing non-empty directories protects existing simulation runs from accidental data overwrites.
    Structuring exports into paired events and manifest files standardizes dataset distribution.

    Args:
        settings: FastRunSettings specifying simulation seed, entity counts, horizon, and split.
        out_dir: Filesystem Path designating the directory where run artifacts must be written.
        configs: Optional WorldConfigs instance holding customized or layered domain configuration dicts.
        layers: Optional list of applied Layer instances to record in manifest metadata.

    Returns:
        Path to the written manifest.json metadata file.

    Raises:
        FileExistsError: If out_dir already exists and contains one or more files or subdirectories.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from world.fast_mode import FastRunSettings, write_world_files
        >>> settings = FastRunSettings(seed=101, n_people=10, n_shops=4, n_days=61, range_name="training")
        >>> with tempfile.TemporaryDirectory() as tmp_dir:
        ...     manifest_path = write_world_files(settings, Path(tmp_dir) / "run")
        ...     manifest_name = manifest_path.name
        >>> manifest_name
        'manifest.json'
    """
    # Guard against overwriting existing data by rejecting non-empty output folders.
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output folder '{out_dir}' already exists and is not empty; nothing was written."
        )

    # Execute simulation lifecycle completely in memory before creating any disk files.
    output = run_fast_world(settings, configs=configs)

    # Ensure parent output directory hierarchy exists prior to writing output files.
    out_dir.mkdir(parents=True, exist_ok=True)

    # Serialize chronological payment events and obtain file cryptographic digest.
    events_path = out_dir / "events.jsonl"
    events_sha256 = write_events_file(output, events_path)

    # Build manifest metadata dictionary linking event counts, settings, file hashes, and layers.
    manifest = build_manifest(settings, output, events_sha256, layers=layers)

    # Write formatted manifest JSON file with explicit UTF-8 encoding and final newline.
    manifest_path = out_dir / "manifest.json"
    manifest_text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")

    # Build and write standardized world card files alongside simulation artifacts.
    card = build_world_card(settings, output, layers=layers)
    write_world_card(card, out_dir)

    # Pass back the filesystem path of the completed run manifest.
    return manifest_path


def _build_parser() -> argparse.ArgumentParser:
    """
    WHAT: Constructs and configures the command-line argument parser for fast-mode world simulation runs.
    It registers options for preset templates, expert files, random seed, entity counts, horizon, and limits.
    Flag definitions specify appropriate data types and documentation strings to assist operators in shells.

    WHY: Separates argument parsing configuration from command-line execution and lifecycle control flow.
    Isolating parser construction into a dedicated helper keeps main() compact and focused on orchestration.
    Centralizing CLI parameter specifications enables unit tests to inspect flag definitions directly.

    Args:
        None: This builder routine takes no positional or keyword parameters.

    Returns:
        Configured ArgumentParser instance ready to parse command-line argument lists.

    Example:
        >>> parser = _build_parser()
        >>> args = parser.parse_args(["--out", "run_dir", "--estimate-only"])
        >>> (str(args.out), args.estimate_only)
        ('run_dir', True)
    """
    parser = argparse.ArgumentParser(description="Run simulated world in fast mode and export events.")
    parser.add_argument("--preset", type=str, default=None, help="Preset template name (tiny, small, medium, large).")
    parser.add_argument("--expert", type=Path, default=None, help="Path to expert YAML configuration file.")
    parser.add_argument("--seed", type=int, default=None, help="Master random seed integer.")
    parser.add_argument("--people", type=int, default=None, help="Citizen population count override.")
    parser.add_argument("--shops", type=int, default=None, help="Commercial shop count override.")
    parser.add_argument("--days", type=int, default=None, help="Simulation duration in days override.")
    parser.add_argument("--range-name", type=str, default=None, help="Dataset split name override.")
    parser.add_argument("--out", type=Path, default=None, help="Target output folder path.")
    parser.add_argument("--max-minutes", type=float, default=None, help="Maximum allowed runtime in minutes.")
    parser.add_argument("--estimate-only", action="store_true", help="Estimate feasibility without running.")
    parser.add_argument("--layer", type=Path, action="append", default=[], help="Path to YAML layer overlay.")
    parser.add_argument("--live", action="store_true", help="Replay simulated events to an HTTP receiver.")
    parser.add_argument("--target", type=str, default=None, help="HTTP receiver endpoint URL.")
    parser.add_argument("--speed", type=str, default=None, help="Replay speed factor (positive number or 'max').")
    return parser


def _validate_cli_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """
    WHAT: Validates inter-dependent command-line flags for fast mode and live mode replay.
    It asserts that --out is supplied unless --live is active, and verifies that --speed is present with --live.
    Violations invoke parser.error to output standard usage messages and exit with status 2.

    WHY: Decouples CLI option validation from workflow orchestration to keep main() compact and focused.
    Validating early ensures invalid parameter combinations fail fast before loading configurations.
    Standard error messages guide operators toward the correct flag combinations.

    Args:
        args: Parsed command-line argument Namespace.
        parser: Active ArgumentParser used to emit formatted error messages.

    Returns:
        None.

    Example:
        >>> parser = _build_parser()
        >>> args = parser.parse_args(["--out", "tmp"])
        >>> _validate_cli_args(args, parser)
    """
    # 1. Require --out folder path whenever --live streaming mode is not active.
    if not args.live and args.out is None:
        parser.error("the following arguments are required: --out")

    # 2. Require explicit --speed specification whenever --live streaming mode is requested.
    if args.live and args.speed is None:
        parser.error("--speed is required when --live is specified (number or 'max')")


def _replay_to_receiver(
    events: list[tuple[str, dict[str, Any]]],
    target: str | None,
    speed: float | None,
    policy: Any,
    output: FastRunOutput,
) -> int:
    """
    WHAT: Dispatches event envelopes to either a specified target URL or an ephemeral LocalReceiver.
    When targeting the local receiver, it verifies that received event payloads match fast mode in order.
    It prints operational progress and payload match diagnostics, returning 0 on match and 1 on mismatch.

    WHY: Decouples target selection and receiver verification from lifecycle coordination in _run_live_mode.
    Isolating network dispatch ensures each helper stays well under the 30-line code limit.
    Verifying received payloads against event_lines guarantees stream fidelity before completion.

    Args:
        events: Chronological list of (event_id, record) tuples built from the simulation run.
        target: Optional destination receiver URL string, or None to spin up a local receiver.
        speed: Simulation speed factor (simulated seconds per real second), or None for max speed.
        policy: LivePolicy instance specifying retry counts, timeouts, and local host settings.
        output: FastRunOutput container holding the authoritative simulation run results.

    Returns:
        Integer status code 0 on successful delivery and verification, or 1 on payload mismatch.

    Example:
        >>> import io, contextlib
        >>> from world.fast_mode import FastRunSettings, run_fast_world, _replay_to_receiver
        >>> from world.live_mode import LivePolicy, build_live_events
        >>> settings = FastRunSettings(101, 10, 4, 61, "training")
        >>> output = run_fast_world(settings)
        >>> events = build_live_events(output)
        >>> policy = LivePolicy("127.0.0.1", 4, 0.5, 2.0, 5.0)
        >>> buf = io.StringIO()
        >>> with contextlib.redirect_stdout(buf):
        ...     code = _replay_to_receiver(events, None, None, policy, output)
        >>> code
        0
    """
    from world.live_mode import HttpEventSender, LocalReceiver, replay

    # 1. Replay to explicit external target endpoint if provided.
    if target is not None:
        print(f"Sending to {target} because you asked.")
        sender = HttpEventSender(target, policy)
        replay(events, sender, speed, policy)
        return 0

    # 2. Replay to ephemeral local receiver and verify received payloads.
    with LocalReceiver(policy) as receiver:
        sender = HttpEventSender(receiver.url, policy)
        report = replay(events, sender, speed, policy)
        matches = receiver.records == [json.loads(line) for line in event_lines(output)]
        match_str = "yes" if matches else "no"
        print(
            f"Sent {report.sent} of {report.total} events to {receiver.url}. "
            f"Received payloads match fast mode: {match_str}"
        )
        return 0 if matches else 1


def _run_live_mode(
    settings: FastRunSettings,
    args: argparse.Namespace,
    configs: WorldConfigs | None = None,
    layers: list[Layer] | None = None,
) -> int:
    """
    WHAT: Replays simulated world events to an HTTP receiver according to live-mode CLI options.
    It runs the fast world simulation, builds live event envelopes, and dispatches them with pacing and retries.
    If no target is given, it verifies against an ephemeral local receiver; if --out is set, it also exports files.

    WHY: Isolates live streaming orchestration from CLI parsing and capacity verification logic.
    Encapsulating live mode into a dedicated helper keeps main() within the 30-line code limit.
    Enforcing payload verification against the local receiver guarantees fast-mode byte parity.

    Args:
        settings: FastRunSettings specifying simulation parameters.
        args: Parsed command-line Namespace containing live, target, speed, and out flags.
        configs: Optional WorldConfigs holding layered simulation configuration dicts.
        layers: Optional list of applied Layer instances for manifest recording.

    Returns:
        Integer exit code 0 on successful delivery and verification, or 1 on delivery error.

    Example:
        >>> import argparse, contextlib, io
        >>> from world.fast_mode import FastRunSettings, _run_live_mode
        >>> settings = FastRunSettings(101, 10, 4, 61, "training")
        >>> args = argparse.Namespace(live=True, target=None, speed="max", out=None)
        >>> buf = io.StringIO()
        >>> with contextlib.redirect_stdout(buf):
        ...     code = _run_live_mode(settings, args)
        >>> code
        0
    """
    from world.live_mode import LiveSendError, build_live_events, read_live_policy

    # 1. Run simulation in memory and prepare live event envelopes.
    output = run_fast_world(settings, configs=configs)
    policy = read_live_policy()
    events = build_live_events(output)
    speed_val = None if args.speed.lower() == "max" else float(args.speed)

    # 2. Dispatch events to target or local receiver, handling delivery errors.
    try:
        status = _replay_to_receiver(events, args.target, speed_val, policy, output)
        if status != 0:
            return status
    except LiveSendError as err:
        print(str(err))
        return 1

    # 3. If output folder is specified alongside --live, export files to disk as well.
    if args.out is not None:
        return _export_and_report(settings, args.out, configs=configs, layers=layers)

    return 0


def _evaluate_capacity(
    settings: FastRunSettings,
    out_dir: Path,
    sizing_config: dict[str, Any],
    max_minutes: float | None,
) -> "SizingDecision":
    """
    WHAT: Benchmarks host hardware and computes resource feasibility against operational machine limits.
    It calibrates throughput and memory cost rates on the local machine before reading available resources.
    The resulting SizingDecision is returned alongside printing diagnostic messages and recommendations.

    WHY: Enforces simulation safety checks before committing to heavy computation or file generation.
    Separating capacity evaluation into a focused helper keeps the CLI orchestrator modular and readable.
    Executing calibration on the target machine guarantees that sizing decisions reflect real hardware speeds.

    Args:
        settings: FastRunSettings specifying citizen population, shop counts, and simulation horizon.
        out_dir: Target filesystem path where simulation output artifacts would be exported.
        sizing_config: Policy configuration dictionary loaded from config/world_sizing.yaml.
        max_minutes: Optional operator runtime override in minutes, defaulting to config limit when None.

    Returns:
        SizingDecision container holding approval status, resource estimate, and diagnostic text.

    Example:
        >>> import contextlib, io, tempfile
        >>> from pathlib import Path
        >>> from world.estimates import read_sizing_config
        >>> from world.fast_mode import FastRunSettings, _evaluate_capacity
        >>> settings = FastRunSettings(101, 10, 4, 61, "training")
        >>> with tempfile.TemporaryDirectory() as tmp_dir:
        ...     buf = io.StringIO()
        ...     with contextlib.redirect_stdout(buf):
        ...         dec = _evaluate_capacity(settings, Path(tmp_dir), read_sizing_config(), 30.0)
        >>> dec.fits
        True
    """
    from world.estimates import calibrate_machine
    from world.machine_limits import read_machine_state
    from world.world_sizing import decide_run

    # 3. Print calibration notice and benchmark hardware execution performance.
    print("Calibrating on this machine...")
    profile = calibrate_machine(sizing_config)

    # 4. Read available host resources and evaluate sizing feasibility.
    default_limit = float(sizing_config["machine_limits"]["max_minutes"])
    effective_max_minutes = max_minutes if max_minutes is not None else default_limit
    state = read_machine_state(out_dir)
    decision = decide_run(settings, profile, state, sizing_config, effective_max_minutes)
    print(decision.message)

    return decision


def _export_and_report(
    settings: FastRunSettings,
    out_dir: Path,
    configs: WorldConfigs | None = None,
    layers: list[Layer] | None = None,
) -> int:
    """
    WHAT: Executes the complete fast-mode simulation and writes output artifacts to the target folder.
    It serializes events to JSON Lines format, constructs the run manifest, and calculates cryptographic digests.
    Summary lines reporting manifest path, event count, and SHA-256 digest are printed to standard output.

    WHY: Isolates export orchestration and summary reporting into a dedicated, clean execution helper.
    Encapsulating disk serialization keeps the top-level main function within strict length boundaries.
    Providing immediate cryptographic confirmation enables shell scripts and operators to audit outputs.

    Args:
        settings: FastRunSettings specifying the validated simulation configuration.
        out_dir: Target filesystem path where events and manifest files must be saved.
        configs: Optional WorldConfigs instance holding customized or layered domain configuration dicts.
        layers: Optional list of applied Layer instances to record in manifest metadata.

    Returns:
        Integer exit code 0 indicating successful simulation execution and export.

    Example:
        >>> import contextlib, io, tempfile
        >>> from pathlib import Path
        >>> from world.fast_mode import FastRunSettings, _export_and_report
        >>> settings = FastRunSettings(101, 10, 4, 61, "training")
        >>> with tempfile.TemporaryDirectory() as tmp_dir:
        ...     buf = io.StringIO()
        ...     with contextlib.redirect_stdout(buf):
        ...         code = _export_and_report(settings, Path(tmp_dir) / "run")
        >>> code
        0
    """
    # 7. Write simulation files to disk and parse manifest metadata.
    manifest_path = write_world_files(settings, out_dir, configs=configs, layers=layers)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Output manifest metadata and file digests for verification.
    print(f"Manifest: {manifest_path}")
    print(f"Events: {manifest_data['event_count']}")
    print(f"SHA-256: {manifest_data['events_sha256']}")
    return 0


def _resolve_cli_settings(
    args: argparse.Namespace,
    sizing_config: dict[str, Any],
    background_config: dict[str, Any] | None = None,
) -> FastRunSettings | None:
    """
    WHAT: Resolves simulation settings from parsed command-line options and outputs diagnostic confirmation.
    It passes options to the resolution engine, intercepting ValueErrors to output plain-English explanations.
    On successful resolution, it prints the resolved population, shops, duration, split, and seed.

    WHY: Decouples command-line parameter extraction and error handling from downstream execution flow.
    Isolating parameter resolution keeps main() compact and focused on lifecycle orchestration.
    Printing resolved dimensions provides immediate feedback verifying knob scaling and preset selection.

    Args:
        args: Parsed command-line Namespace containing candidate parameter flags.
        sizing_config: Policy configuration dictionary loaded from config/world_sizing.yaml.
        background_config: Optional background realism dictionary for festival bounds validation.

    Returns:
        Validated FastRunSettings instance, or None if parameter resolution encountered a ValueError.

    Example:
        >>> import argparse, contextlib, io
        >>> from world.estimates import read_sizing_config
        >>> from world.fast_mode import _resolve_cli_settings
        >>> args = argparse.Namespace(
        ...     seed=101, preset=None, people=60, shops=12,
        ...     days=61, range_name="training", expert=None
        ... )
        >>> buf = io.StringIO()
        >>> with contextlib.redirect_stdout(buf):
        ...     s = _resolve_cli_settings(args, read_sizing_config())
        >>> (s.n_people, s.n_shops)
        (60, 12)
    """
    from world.world_sizing import resolve_settings

    # 1. Resolve simulation parameters across expert, preset, and explicit pathways.
    try:
        settings = resolve_settings(
            seed=args.seed,
            preset=args.preset,
            n_people=args.people,
            n_shops=args.shops,
            n_days=args.days,
            range_name=args.range_name,
            expert_path=args.expert,
            sizing_config=sizing_config,
            background_config=background_config,
        )
    except ValueError as err:
        print(str(err))
        return None

    # Print confirmed world dimensions for operator visibility.
    people_info = f"{settings.n_people} people, {settings.n_shops} shops"
    time_info = f"{settings.n_days} days, range '{settings.range_name}', seed {settings.seed}"
    print(f"Resolved settings: {people_info}, {time_info}")
    return settings


def main(argv: list[str] | None = None) -> int:
    """
    WHAT: Command-line interface entry point for executing world simulations in fast mode.
    It parses parameters across preset, knob, and expert modes, verifies machine capacity, and runs simulation.
    If resources are insufficient, it displays a plain-English refusal with actionable suggestions and exits 1.

    WHY: Enables operators to run calibrated full-world simulations safely from shells or automation scripts.
    Pre-flight capacity checks protect developer laptops and servers against runaway memory and storage usage.
    Providing clear parameter resolution and cryptographic digests ensures transparency and reproducibility.

    Args:
        argv: Optional list of command-line argument strings, defaulting to sys.argv when None.

    Returns:
        Integer exit status code (0 for success or fitting estimate, 1 on refusal or configuration error).

    Example:
        >>> import contextlib, io, tempfile
        >>> from world.fast_mode import main
        >>> with tempfile.TemporaryDirectory() as tmp_dir:
        ...     buf = io.StringIO()
        ...     with contextlib.redirect_stdout(buf):
        ...         code = main([
        ...             "--seed", "101", "--people", "10", "--shops", "4",
        ...             "--days", "61", "--range-name", "training", "--out", tmp_dir + "/run"
        ...         ])
        >>> code
        0
    """
    from world.estimates import read_sizing_config

    # 1. Parse and validate command-line arguments.
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_cli_args(args, parser)

    # 2. Read baseline configuration and apply specified layer overlays.
    base_configs = read_world_configs()
    loaded_layers: list[Layer] = []
    try:
        for layer_path in args.layer:
            loaded_layers.append(read_layer(layer_path))
        layered_configs, changes = apply_layers(base_configs, loaded_layers)
    except ValueError as err:
        print(str(err))
        return 1

    # 3. Resolve simulation parameters using layered background realism config.
    sizing_config = read_sizing_config()
    bg_cfg = layered_configs.background_realism
    settings = _resolve_cli_settings(args, sizing_config, background_config=bg_cfg)
    if settings is None:
        return 1

    # 4. Reject existing non-empty output directories before performing calibration.
    if args.out is not None and args.out.exists() and any(args.out.iterdir()):
        print(f"Output folder '{args.out}' already exists and is not empty; nothing was written.")
        return 1

    # 5. Print effective-world summary describing applied layers and parameter state.
    print(describe_effective_world(loaded_layers, changes, layered_configs))

    # 6. Calibrate host performance and evaluate machine limits against sizing policy.
    check_dir = args.out if args.out is not None else Path(".")
    decision = _evaluate_capacity(settings, check_dir, sizing_config, args.max_minutes)
    if args.estimate_only or not decision.fits:
        return 0 if (args.estimate_only and decision.fits) else 1

    # 7. Execute simulation in live streaming mode or traditional disk export mode.
    if args.live:
        return _run_live_mode(settings, args, configs=layered_configs, layers=loaded_layers)
    return _export_and_report(settings, args.out, configs=layered_configs, layers=loaded_layers)


if __name__ == "__main__":
    raise SystemExit(main())
