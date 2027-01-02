"""A8: H2/STO-3G UCCSD VQE bond scan against an FCI reference."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from h2_common import build_h2_problem, total_energy_hartree


def solve_one(distance: float, maxiter: int=300, tolerance: float=1e-8, seed: int=7) -> dict:
    from qiskit.quantum_info import Statevector
    item=build_h2_problem(distance)
    ansatz=item.ansatz
    n_params=ansatz.num_parameters
    rng=np.random.default_rng(seed)
    x0=np.zeros(n_params, dtype=float)
    if n_params: x0=rng.normal(0.0, 0.01, size=n_params)
    evaluations=0
    def objective(theta):
        nonlocal evaluations
        bound=ansatz.assign_parameters(dict(zip(ansatz.parameters, theta)), inplace=False)
        state=Statevector.from_instruction(bound)
        value=float(np.real(state.expectation_value(item.qubit_hamiltonian)))
        evaluations += 1
        return value
    if n_params:
        opt=minimize(objective, x0, method=' COBYLA'.strip(),
                     options={'maxiter':int(maxiter), 'rhobeg':0.2, 'tol':float(tolerance)})
        theta=np.asarray(opt.x, dtype=float)
        electronic=float(opt.fun)
        converged=bool(opt.success)
        message=str(opt.message)
        iterations=int(getattr(opt, 'nfev', evaluations))
    else:
        theta=x0; electronic=objective(theta); converged=True; message='No variational parameters'; iterations=1
    vqe_total=total_energy_hartree(electronic, item.problem)
    error=vqe_total-item.reference_energy_hartree
    return {
        'distance_angstrom':float(distance), 'num_qubits':int(ansatz.num_qubits),
        'num_parameters':int(n_params), 'vqe_electronic_energy_hartree':electronic,
        'vqe_total_energy_hartree':vqe_total,
        'fci_total_energy_hartree':item.reference_energy_hartree,
        'absolute_error_hartree':abs(float(error)),
        'absolute_error_millihartree':abs(float(error))*1000.0,
        'signed_error_millihartree':float(error)*1000.0,
        'converged':converged, 'optimizer_message':message,
        'optimizer_evaluations':iterations, 'optimal_parameters':theta.tolist(),
        'ansatz_qasm_note':'Circuit is reconstructed from geometry and optimal_parameters; no QASM serialization assumed.'
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/a8_h2_vqe.json')
    p.add_argument('--output',default='logs/a8/h2_vqe_results.json')
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text(encoding='utf-8'))
    distances=[float(x) for x in cfg['bond_lengths_angstrom']]
    if not distances or any(x<=0 for x in distances): raise ValueError('bond_lengths_angstrom must be non-empty and positive')
    results=[]
    for i,d in enumerate(distances,1):
        print(f'A8 {i}/{len(distances)}: H2 bond={d:.3f} A',flush=True)
        row=solve_one(d,int(cfg.get('maxiter',300)),float(cfg.get('tolerance',1e-8)),int(cfg.get('seed',7)))
        results.append(row)
        print(f"  VQE={row['vqe_total_energy_hartree']:.10f} Ha | FCI={row['fci_total_energy_hartree']:.10f} Ha | error={row['absolute_error_millihartree']:.4f} mHa | converged={row['converged']}",flush=True)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    payload={'schema_version':1,'milestone':'A8','method':'PySCF integrals + Jordan-Wigner + UCCSD + statevector VQE (SciPy COBYLA)','basis':'STO-3G','molecule':'H2','energy_unit':'Hartree','error_unit':'millihartree','reference':'Qiskit Nature GroundStateEigensolver + NumPyMinimumEigensolver (FCI)','results':results}
    out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    with out.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
        fields=[k for k,v in results[0].items() if not isinstance(v,list)]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([{k:v for k,v in r.items() if k in fields} for r in results])
    print(f'Saved {out.resolve()}')
if __name__=='__main__': main()
