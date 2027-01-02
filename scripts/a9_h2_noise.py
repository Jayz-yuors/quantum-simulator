"""A9: depolarizing-noise density-matrix study using A8 optimized UCCSD parameters."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from h2_common import build_h2_problem


def noisy_energy(distance:float, parameters:list[float], p1:float, p2:float, shots:int=0) -> dict:
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    from qiskit.quantum_info import DensityMatrix
    item=build_h2_problem(distance)
    ansatz=item.ansatz
    if len(parameters)!=ansatz.num_parameters:
        raise ValueError(f'Parameter count mismatch at {distance} A: expected {ansatz.num_parameters}, got {len(parameters)}')
    bound=ansatz.assign_parameters(dict(zip(ansatz.parameters,parameters)),inplace=False)
    # Aer density-matrix noise is applied to the transpiled u and cx basis gates.
    noise=NoiseModel()
    if p1>0: noise.add_all_qubit_quantum_error(depolarizing_error(p1,1),'u')
    if p2>0: noise.add_all_qubit_quantum_error(depolarizing_error(p2,2),'cx')
    sim=AerSimulator(method='density_matrix',noise_model=noise)
    circuit=transpile(bound,sim,basis_gates=['u','cx'],optimization_level=0)
    circuit.save_density_matrix()
    result=sim.run(circuit,shots=1).result()
    rho=DensityMatrix(result.data(0)['density_matrix'])
    energy=float(np.real(rho.expectation_value(item.qubit_hamiltonian)))
    # Ideal energy evaluated at identical A8 parameters; useful to separate noise shift from optimizer error.
    from qiskit.quantum_info import Statevector
    ideal=float(np.real(Statevector.from_instruction(bound).expectation_value(item.qubit_hamiltonian)))
    return {
        'distance_angstrom':float(distance),'num_qubits':int(ansatz.num_qubits),
        'one_qubit_depolarizing_probability':float(p1),'two_qubit_depolarizing_probability':float(p2),
        'ideal_electronic_energy_hartree':ideal,'noisy_electronic_energy_hartree':energy,
        'noise_energy_shift_millihartree':(energy-ideal)*1000.0,
        'density_matrix_trace_real':float(np.real(np.trace(np.asarray(rho.data)))),
        'density_matrix_trace_imag':float(np.imag(np.trace(np.asarray(rho.data)))),
        'noise_model':'local depolarizing error on transpiled u (1q) and cx (2q) gates',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/a9_h2_noise.json')
    p.add_argument('--a8-results',default='logs/a8/h2_vqe_results.json')
    p.add_argument('--output',default='logs/a9/h2_noise_results.json')
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text(encoding='utf-8'))
    source=json.loads(Path(a.a8_results).read_text(encoding='utf-8'))
    by_distance={round(float(r['distance_angstrom']),10):r for r in source['results']}
    results=[]
    for d in cfg['bond_lengths_angstrom']:
        key=round(float(d),10)
        if key not in by_distance: raise ValueError(f'A8 result missing bond length {d}; run A8 with matching distances first')
        params=by_distance[key]['optimal_parameters']
        for p1,p2 in cfg['noise_scenarios']:
            row=noisy_energy(float(d),params,float(p1),float(p2)); results.append(row)
            print(f"A9 H2 {d} A | p1={p1:g}, p2={p2:g} | shift={row['noise_energy_shift_millihartree']:.4f} mHa",flush=True)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'schema_version':1,'milestone':'A9','reference_a8_results':str(Path(a.a8_results)),'results':results},indent=2),encoding='utf-8')
    print(f'Saved {out.resolve()}')
if __name__=='__main__': main()
