"""Run optional CPU integration using the archived CALVADOS OpenMM systems."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

from analysis import DATA, OUT, REFERENCE, read_rows, save_json
from dynamics import case_name, configuration


def run(name, steps):
    import openmm
    from openmm import LangevinMiddleIntegrator, Platform, XmlSerializer, app, unit

    cases = {case_name(item) for item in read_rows(REFERENCE / "simulation_systems.csv")}
    if name not in cases:
        raise ValueError(f"Choose a case from: {sorted(cases)}")
    config = configuration(name)
    if not 0 < steps <= config["steps"]:
        raise ValueError(f"Use 1 to {config['steps']} integration steps")
    source = DATA / "trajectories" / name
    system = XmlSerializer.deserialize((source / "system.xml").read_text(encoding="utf-8"))
    pdb = app.PDBFile(str(source / "start.pdb"))
    if system.getNumParticles() != pdb.topology.getNumAtoms():
        raise ValueError(f"Topology mismatch: {name}")
    integrator = LangevinMiddleIntegrator(config["temp"] * unit.kelvin,
                                         config["friction_coeff"] / unit.picosecond, .01 * unit.picosecond)
    integrator.setRandomNumberSeed(config["random_number_seed"])
    if sys.platform == "win32" and "CPU" not in {Platform.getPlatform(index).getName() for index in range(Platform.getNumPlatforms())}:
        plugin = Path(openmm.__file__).resolve().parents[1] / "OpenMM.libs/lib/plugins/OpenMMCPU.dll"
        old_dir = Path.cwd()
        try:
            os.chdir(plugin.parent)
            Platform.loadPluginLibrary("./OpenMMCPU.dll")
        finally:
            os.chdir(old_dir)
    simulation = app.Simulation(pdb.topology, system, integrator, Platform.getPlatformByName("CPU"),
                                {"Threads": str(config["threads"])})
    simulation.context.setPositions(pdb.positions)
    print(f"Minimizing {name} before {steps} steps", flush=True)
    simulation.minimizeEnergy()
    output = OUT / "md" / name / str(steps)
    output.mkdir(parents=True, exist_ok=True)
    stride = min(steps, config["wfreq"])
    simulation.reporters.append(app.DCDReporter(str(output / "generated.dcd"), stride))
    simulation.step(steps)
    state = simulation.context.getState(getEnergy=True, getPositions=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    if not math.isfinite(energy):
        raise ValueError("Nonfinite MD energy")
    with (output / "final.pdb").open("w", encoding="ascii") as stream:
        app.PDBFile.writeFile(pdb.topology, state.getPositions(), stream)
    report = dict(case=name, steps=simulation.currentStep, stride=stride, potential_energy_kJ_mol=energy)
    save_json(output / "run.json", report)
    return report
