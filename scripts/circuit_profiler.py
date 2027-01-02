from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any
from qiskit import QuantumCircuit

ONE_QUBIT = {"id","h","x","y","z","s","sdg","t","tdg","sx","sxdg","rx","ry","rz","p","u","u1","u2","u3"}
TWO_QUBIT = {"cx","cy","cz","ch","swap","iswap","dcx","crx","cry","crz","cp","cu","rzz","rxx","ryy"}
CLIFFORD = {"id","h","x","y","z","s","sdg","cx","cz","swap"}

@dataclass
class CircuitProfile:
    num_qubits: int
    num_clbits: int
    depth: int
    total_operations: int
    gate_counts: dict[str,int]
    single_qubit_gate_count: int
    two_qubit_gate_count: int
    multi_qubit_gate_count: int
    measurement_count: int
    barrier_count: int
    other_operation_counts: dict[str,int]
    two_qubit_edges: list[list[int]]
    unique_two_qubit_edges: int
    connectivity_density: float
    connected_components: int
    is_connected: bool
    is_clifford_only: bool
    has_measurements: bool
    has_parameterized_gates: bool
    def to_dict(self) -> dict[str,Any]:
        return asdict(self)

def _components(n, edges):
    adj=[set() for _ in range(n)]
    for a,b in edges: adj[a].add(b); adj[b].add(a)
    seen=set(); count=0
    for start in range(n):
        if start in seen: continue
        count+=1; stack=[start]; seen.add(start)
        while stack:
            for nxt in adj[stack.pop()]:
                if nxt not in seen: seen.add(nxt); stack.append(nxt)
    return count

def profile_circuit(circuit: QuantumCircuit) -> CircuitProfile:
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("Expected qiskit.QuantumCircuit.")
    counts=Counter(); edges=set(); one=two=multi=meas=barriers=0
    other=Counter(); clifford=True; parameterized=False
    for inst in circuit.data:
        op=inst.operation; name=op.name.lower()
        qids=[circuit.find_bit(q).index for q in inst.qubits]
        counts[name]+=1
        if name=="measure":
            meas+=1; clifford=False; continue
        if name=="barrier":
            barriers+=1; continue
        if any(bool(getattr(p,"parameters",set())) for p in op.params):
            parameterized=True
        if name in ONE_QUBIT and len(qids)==1: one+=1
        elif name in TWO_QUBIT and len(qids)==2:
            two+=1; a,b=sorted(qids)
            if a!=b: edges.add((a,b))
        elif len(qids)>2:
            multi+=1; other[name]+=1; clifford=False
        else:
            other[name]+=1; clifford=False
        if name not in CLIFFORD: clifford=False
    n=circuit.num_qubits; possible=n*(n-1)//2
    comps=_components(n,edges) if n else 0
    return CircuitProfile(
        n,circuit.num_clbits,int(circuit.depth()),sum(counts.values()),
        dict(sorted(counts.items())),one,two,multi,meas,barriers,
        dict(sorted(other.items())),[list(e) for e in sorted(edges)],len(edges),
        len(edges)/possible if possible else 0.0,comps,n>0 and comps==1,
        clifford,meas>0,parameterized)
