"""Shared H2/STO-3G construction for A8 and A9."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass
class H2Problem:
    distance_angstrom: float
    problem: Any
    qubit_hamiltonian: Any
    ansatz: Any
    mapper: Any
    reference_energy_hartree: float


def build_h2_problem(distance_angstrom: float) -> H2Problem:
    if not 0.2 <= float(distance_angstrom) <= 4.0:
        raise ValueError("H2 bond distance must be between 0.2 and 4.0 Angstrom")
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
    from qiskit_nature.units import DistanceUnit
    from qiskit_nature.second_q.algorithms import GroundStateEigensolver
    from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver

    driver = PySCFDriver(
        atom=f"H 0 0 0; H 0 0 {float(distance_angstrom)}",
        basis="sto3g", charge=0, spin=0, unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()
    mapper = JordanWignerMapper()
    fermionic_hamiltonian = problem.hamiltonian.second_q_op()
    qubit_hamiltonian = mapper.map(fermionic_hamiltonian)
    hf = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper)
    ansatz = UCCSD(
        problem.num_spatial_orbitals, problem.num_particles, mapper,
        initial_state=hf,
    )
    exact_solver = GroundStateEigensolver(mapper, NumPyMinimumEigensolver())
    exact_result = exact_solver.solve(problem)
    # total_energies includes nuclear repulsion; use it as the FCI reference.
    reference = float(exact_result.total_energies[0].real)
    return H2Problem(float(distance_angstrom), problem, qubit_hamiltonian,
                     ansatz, mapper, reference)


def total_energy_hartree(electronic_energy: float, problem: Any) -> float:
    """Convert electronic Hamiltonian expectation to total molecular energy."""
    return float(electronic_energy) + float(problem.nuclear_repulsion_energy)
