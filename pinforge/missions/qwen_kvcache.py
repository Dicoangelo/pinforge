"""PinForge Mission #2 (Real LLM Workload): Live Qwen2.5-1.5B KV-Cache Compression.

Hooks directly into Hugging Face DynamicCache (past_key_values) across all 28 GQA
layers of locally cached Qwen/Qwen2.5-1.5B (local_files_only=True, zero network),
literally bit-packs K and V tensors into uint8 code buffers with exact FP16 metadata
headers, unpacks strictly from those bytes back into FP16 DynamicCache, and evaluates:
- Real next-token continuation perplexity (PPL and Delta-PPL vs FP16 oracle)
- Real next-token logit KL divergence KL(P_fp16 || P_quant)
- Multi-layer Key and Value cosine fidelity across layers 0..27
- Real Needle-in-a-Haystack 6-digit passkey exact retrieval accuracy (20 prompts)
- Exact KV-cache memory footprint in bytes and MB (including every metadata byte)

Methods compared on identical frozen FP16 prefill tensors (exact paired evaluation):
1. fp16_oracle: uncompressed FP16 baseline
2. uniform_per_token: per-(head, token) min-max uniform quantization (4 B/head/tok hdr)
3. kivi_per_channel_k: KIVI-style per-channel K + per-token V min-max uniform
4. pinforge_raw_fwht_lm: pure per-token FWHT + Lloyd-Max Gaussian ablation (0 ch hdr)
5. pinforge_quasiquant_kv: prompt-local per-channel mean-centered K (2 B/head/ch hdr,
   half of KIVI) + FWHT + Panter-Dite Gaussian Lloyd-Max + per-token FP16 MMSE scale
   (2 B/head/tok hdr, half of per-token min-max) on K and V; zero external training.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from pinforge.missions.vector_quant import (
    FWHTPlan,
    _bits_from_packed_payload,
    _bytes_from_bit_parts,
    _pack_nbits,
    _quantize_thresholds,
    _unpack_nbits,
    lloyd_max_gaussian,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B"
_FWHT_ROUNDS = 2
_DIGIT6_RE = re.compile(r"\b\d{6}\b")

# Eight diverse, original, non-repetitive public technical/scientific passages.
# Zero private, personal, or employer text.
PUBLIC_PASSAGES: tuple[tuple[str, str], ...] = (
    (
        "distributed_consensus",
        (
            "Modern distributed consensus protocols separate safety from liveness so that "
            "asynchronous network delays never cause conflicting commits across state-machine "
            "replicas. In Paxos and Raft, each quorum intersection guarantees that any newly elected "
            "leader observes every previously committed log entry before accepting new client writes. "
            "Terms or ballot numbers establish a strict partial order over leadership epochs, "
            "allowing stale leaders partitioned from the majority to step down immediately once they "
            "encounter a higher term in any RPC response. Log matching further ensures that if two "
            "replicas agree on the index and term of an entry, all preceding entries in their logs "
            "are identical by induction. When faults escalate from crash-stop failures to Byzantine "
            "behavior, protocols such as Practical Byzantine Fault Tolerance add a prepare and commit "
            "round over three f plus one replicas, ensuring that any two quorums of size two f plus "
            "one intersect in at least one honest node. Leader-pivoted variants like HotStuff "
            "pipeline voting phases and aggregate threshold signatures to reduce authenticator "
            "complexity from quadratic to linear in cluster size.\n\n"
            "Storage engines couple replicated write-ahead logs with crash-consistent local "
            "structures. Log-structured merge trees buffer incoming mutations inside an in-memory "
            "memtable backed by a sequential append-only log, then flush sorted immutable SSTable "
            "runs to disk. Background compaction merges overlapping key ranges, removes tombstones, "
            "and maintains Bloom filters so point lookups skip irrelevant files without touching "
            "storage. By contrast, copy-on-write B-trees update leaf pages along a root-to-leaf path "
            "into newly allocated blocks and atomically swap the superblock pointer during "
            "checkpoints. Multi-version concurrency control attaches monotonically increasing commit "
            "timestamps to tuple versions, letting analytical range scans read consistent historical "
            "snapshots without acquiring blocking locks against concurrent point updates. Write-skew "
            "anomalies under snapshot isolation require explicit conflict tracking or serializable "
            "dependency graphs so cycles of read-write antidependencies abort before commit.\n\n"
            "Across wide-area deployments, speed-of-light latency bounds throughput whenever "
            "linearizable operations require a cross-region round trip to a majority quorum. "
            "Deterministic transaction systems mitigate multi-round two-phase commit stalls by "
            "ordering batches of transaction intents prior to local execution, guaranteeing identical "
            "final state on every shard without holding distributed locks across network hops. Lease "
            "reads let a leader serve local queries without contacting followers provided bounded "
            "clock drift ensures the lease cannot overlap with a new leader election. When clocks "
            "drift beyond expected margins, TrueTime-style uncertainty intervals force commit-wait "
            "delays until the latest possible instant of the previous transaction has safely passed "
            "worldwide. Operators combine shard placement policies, adaptive hedging against slow "
            "followers, and tail-latency SLO budgets rather than mean latency metrics, because rare "
            "stragglers compound multiplicatively across fan-out microservice trees and parallel "
            "scatter-gather queries. Graceful degradation sheds low-priority batch traffic before "
            "admission queues saturate memory, while backpressure signals propagate end-to-end from "
            "disk fsync stalls to ingress load balancers so recovery remains predictable after sudden "
            "regional link flaps or power-domain failover drills."
        ),
    ),
    (
        "quantum_error_correction",
        (
            "Fault-tolerant quantum computation protects fragile superposition states against "
            "continuous decoherence by encoding logical qubits redundantly inside entangled subspaces "
            "of many physical qubits. Stabilizer codes specify this protected codespace as the "
            "simultaneous plus-one eigenspace of commuting multi-qubit Pauli operators. Measuring "
            "each stabilizer generator projects arbitrary continuous errors into discrete Pauli "
            "faults and yields a binary syndrome vector without revealing the encoded logical "
            "amplitudes. In planar rotated surface codes of distance d, data qubits sit on grid "
            "vertices while alternating X-type and Z-type ancilla qubits occupy interior faces and "
            "boundary semi-faces. Because every stabilizer acts locally on at most four neighboring "
            "data qubits, surface codes map naturally onto two-dimensional superconducting and "
            "neutral-atom hardware layouts. A logical operator forms a continuous chain spanning "
            "opposite boundaries of the lattice, so at least d coordinated single-qubit faults are "
            "required to induce an undetected logical error under ideal noiseless syndrome "
            "extraction.\n\n"
            "Realistic hardware introduces gate depolarizing noise, idle dephasing, state-preparation "
            "errors, and faulty syndrome measurements. To separate transient measurement flips from "
            "persistent data errors, stabilizers are measured repeatedly over d rounds, turning "
            "decoding into a three-dimensional spacetime inference problem. Each detector compares "
            "consecutive rounds of the same stabilizer via exclusive-or so noiseless operation "
            "produces zero. Minimum-weight perfect matching models the detector error graph by "
            "decomposing multi-body Pauli faults into pairs of detector flips weighted by negative "
            "log-likelihood ratios. That decomposition is exact for independent bit-flip errors but "
            "discards higher-order hyperedges created by Y errors and correlated two-qubit CNOT hook "
            "faults. Belief propagation operates directly on the native parity-check hypergraph by "
            "passing extrinsic log-likelihood ratio messages between check nodes and fault variables, "
            "preserving correlations discarded by pairwise matching graphs. Short four-cycles in "
            "topological codes can cause standard min-sum updates to oscillate among degenerate error "
            "patterns, motivating damped message schedules, disordered memory weights, and "
            "ordered-statistics post-processing that solves for the minimum-weight consistent "
            "correction via Gaussian elimination over GF(2).\n\n"
            "While planar surface codes achieve high circuit-level thresholds near one percent, their "
            "encoding rate vanishes asymptotically because each logical qubit requires order "
            "d-squared physical qubits. Quantum low-density parity-check codes overcome this spatial "
            "overhead by allowing long-range couplers or reconfigurable atom shuttling. Bivariate "
            "bicycle codes define commuting parity-check blocks as sparse polynomials over quotient "
            "rings, packing twelve logical qubits into one hundred forty-four data qubits with "
            "distance twelve and check weight six. Because check weight exceeds two, standard "
            "matching cannot run on these hypergraphs directly, making fast multi-round iterative "
            "solvers essential for real-time decoding within microsecond superconducting cycle "
            "budgets."
        ),
    ),
    (
        "compilers_and_ssa",
        (
            "Optimizing compilers translate high-level programming constructs into target machine "
            "instructions by lowering source syntax through progressively more explicit intermediate "
            "representations. Static single assignment form enforces the invariant that every virtual "
            "register receives a definition at exactly one program point. At control-flow join blocks "
            "where distinct incoming edges supply different versions of the same source variable, phi "
            "nodes select the matching value according to the predecessor edge executed at runtime. "
            "Computing minimal SSA placement relies on dominance frontiers derived from the dominator "
            "tree of the control-flow graph: a block belongs to the dominance frontier of node n "
            "whenever n dominates a predecessor of that block without strictly dominating the block "
            "itself. Because every use directly identifies its unique reaching definition, sparse "
            "analyses such as constant propagation, dead-code elimination, and global value numbering "
            "operate efficiently over def-use chains without tracking quadratic bit-vector dataflow "
            "sets across every basic block.\n\n"
            "Loop optimizations account for a large share of numerical and systems performance gains. "
            "Natural loops identified via back edges to dominating headers undergo induction variable "
            "analysis, loop-invariant code motion, unswitching of loop-independent branches, and "
            "polyhedral affine scheduling. Tiling partitions deep iteration spaces into rectangular "
            "blocks sized to fit inside L1 and L2 data caches, converting DRAM-bound matrix sweeps "
            "into compute-bound inner kernels that maximize arithmetic intensity. Auto-vectorizers "
            "check memory aliasing bounds using scalar evolution expressions and either emit runtime "
            "overlap guards or leverage strict restrict annotations before packing contiguous scalar "
            "lanes into SIMD registers. Strength reduction turns expensive integer multiplications "
            "inside pointer stride arithmetic into cheaper additions across consecutive iterations.\n\n"
            "Instruction selection matches DAG subtrees of lowered operations against target patterns "
            "via dynamic programming cost models, balancing instruction count, addressing modes, and "
            "latency. Register allocation then maps unbounded SSA temporaries onto a finite physical "
            "register file. Graph-coloring allocators build interference graphs whose edges link "
            "simultaneously live values, iteratively simplifying low-degree nodes and spilling "
            "high-cost candidates onto stack frames when chromatic number exceeds capacity. "
            "Linear-scan allocators trade modest spill overhead for compile-time speed in "
            "just-in-time engines by sorting live intervals chronologically. Instruction scheduling "
            "arranges independent operations across out-of-order execution units to hide memory load "
            "latencies while avoiding excessive register pressure. Finally, link-time optimization "
            "merges call graphs across translation units to unlock cross-module inlining, "
            "devirtualization, and profile-guided basic-block layout that reduces instruction-cache "
            "misses and branch mispredicts.\n\n"
            "Modern managed runtimes extend these static pipelines with tiered adaptive compilation. "
            "Cold functions begin in a fast bytecode interpreter that collects branch frequencies, "
            "call-target histograms, and allocation-site escape statistics with negligible startup "
            "delay. Once invocation counters cross a warmth threshold, a baseline JIT lowers hot "
            "methods quickly without expensive global optimization passes, and persistently critical "
            "loops graduate to an optimizing compiler that speculatively specializes polymorphic call "
            "sites behind compact type guards. If an unseen runtime class violates a speculative "
            "assumption, deoptimization reconstructs exact interpreter stack frames from side-table "
            "metadata and resumes safely without corrupting observable semantics. Escape analysis "
            "identifies short-lived objects that never leave the current activation frame, replacing "
            "heap allocations with scalarized register fields to reduce garbage-collection pauses."
        ),
    ),
    (
        "systems_and_memory",
        (
            "Modern processors bridge the multi-order-of-magnitude latency gap between execution "
            "pipelines and main DRAM through layered set-associative caches organized into "
            "sixty-four-byte cache lines. Hardware cache coherence protocols such as MESI and MOESI "
            "label each resident line as modified, exclusive, shared, owned, or invalid so concurrent "
            "cores never observe stale committed writes. When two threads modify logically unrelated "
            "variables mapped onto the same cache line, false sharing triggers repeated ownership "
            "invalidations across the interconnect fabric, silently degrading throughput even in "
            "completely lock-free algorithms. Padding hot per-core counters to cache-line boundaries "
            "eliminates unnecessary ping-pong traffic. On multi-socket servers with non-uniform "
            "memory access topologies, remote memory fetches traverse inter-socket links with "
            "substantially higher latency and lower aggregate bandwidth than local controller "
            "accesses, making first-touch page allocation and thread pinning essential for "
            "predictable tail latency.\n\n"
            "Virtual memory gives every process an isolated linear address space backed by "
            "multi-level radix page tables. Because walking four or five memory levels on every load "
            "would devastate throughput, translation lookaside buffers cache recent "
            "virtual-to-physical mappings close to the load-store unit. Working sets spanning "
            "hundreds of megabytes in tensor engines or in-memory indexes suffer frequent TLB misses "
            "under standard four-kilobyte pages; transparent huge pages expand entries to two "
            "megabytes or one gigabyte, shrinking table depth and boosting effective TLB reach "
            "dramatically. Operating systems reclaim memory pressure using clock-pro or "
            "multi-generational LRU heuristics that differentiate streaming scans from repeatedly "
            "accessed working pages. Copy-on-write fork semantics defer physical duplication until a "
            "process mutates a shared page, while demand paging avoids materializing untouched zero "
            "regions.\n\n"
            "High-throughput I/O paths avoid kernel-crossing syscalls and redundant buffer copies "
            "through shared memory rings. Submission and completion queues decouple producer and "
            "consumer pacing via single-producer single-consumer acquire-release memory ordering, "
            "eliminating contended atomic compare-and-swap loops under high packet or telemetry "
            "rates. Asynchronous interfaces such as io_uring submit batches of storage and socket "
            "operations with a single ring pointer update and optional kernel-side polling threads. "
            "On the network side, zero-copy receive queues DMA packet payloads straight into pinned "
            "user buffers while pacing controllers enforce congestion window fairness against shallow "
            "switch buffers. Profiling such systems combines hardware performance counters for L3 "
            "misses, front-end stalls, and branch mispredictions with flame graphs capturing real "
            "wake-up latency across scheduler queues and kernel lock wait lists.\n\n"
            "Containerized multi-tenant deployments layer Linux namespaces and control groups over "
            "these kernel primitives to enforce CPU bandwidth quotas, memory high-water throttling, "
            "and isolated network stacks without hypervisor trap overhead. Virtual switches route "
            "packets across container pairs using eBPF programs verified statically for bounded loops "
            "and safe pointer arithmetic, enabling socket-level policy enforcement and low-overhead "
            "telemetry straight inside the kernel datapath. Crash-consistent filesystems journal "
            "metadata mutations with write barriers that honor storage device cache-flush semantics, "
            "ensuring sudden power loss never leaves dangling directory entries or cross-linked "
            "allocation bitmaps when recovering large persistent indexes or append-only logs."
        ),
    ),
    (
        "cryptography_and_zk",
        (
            "Public-key cryptography protects confidentiality and message authenticity across "
            "untrusted networks using computational problems believed intractable for classical "
            "adversaries. Elliptic curve signature schemes such as Ed25519 operate over twisted "
            "Edwards curves defined over prime fields, producing compact sixty-four-byte signatures "
            "with deterministic nonce derivation that prevents catastrophic private-key recovery "
            "caused by flawed random number generators. Complete addition formulas eliminate "
            "exceptional branching cases, simplifying constant-time implementations that resist "
            "cache-timing and branch-prediction side channels. Authenticated encryption modes combine "
            "stream ciphers with universal polynomial hash authenticators over finite fields so any "
            "single-bit ciphertext modification triggers immediate decryption rejection prior to "
            "releasing unverified plaintext buffers to downstream parsers.\n\n"
            "Because Shor's algorithm solves integer factorization and discrete logarithms in "
            "polynomial time on fault-tolerant quantum computers, post-quantum standards transition "
            "key encapsulation and digital signatures to structured lattice assumptions. Module "
            "Learning With Errors hides secret polynomial vectors inside noisy linear combinations "
            "over cyclotomic quotient rings modulo a small prime. Fast Number Theoretic Transforms "
            "accelerate polynomial multiplication from quadratic to nearly linear complexity, "
            "matching modern elliptic curve speed at the cost of kilobyte-scale keys and signatures. "
            "Fiat-Shamir with aborts transforms interactive lattice identification rounds into "
            "non-interactive signatures by rejection-sampling candidate responses until they fall "
            "inside a box independent of the secret key, preventing statistical leakage across "
            "millions of signatures. Hybrid deployments pair classical curve handshakes with lattice "
            "encapsulations so traffic stays secure unless both mathematical families break "
            "simultaneously.\n\n"
            "Verifiable computation complements encryption through Merkle transparency logs and "
            "zero-knowledge proofs. RFC 6962 binary Merkle trees hash leaves with a zero "
            "domain-separation byte and internal nodes with a one byte, blocking second-preimage "
            "ambiguity between leaf digests and concatenated internal hashes. Any inclusion proof "
            "authenticates membership among millions of records using logarithmically many sibling "
            "digests. Succinct zero-knowledge arguments compile arbitrary computations into "
            "arithmetic circuits or polynomial identity checks, enabling provers to convince "
            "verifiers that a deterministic state transition respected every invariant without "
            "exposing private witness inputs. Folding schemes incrementally accumulate repeated step "
            "proofs into compact running instances, avoiding full recursive circuit verification "
            "overhead at every intermediate step.\n\n"
            "Operational key management underpins theoretical cipher strength throughout production "
            "lifecycles. Hardware security modules generate master entropy from physical noise "
            "sources and restrict private signing keys inside tamper-evident silicon boundaries so "
            "compromised application hosts can only request rate-limited signatures rather than "
            "extract raw key material. Envelope encryption wraps short-lived per-object data keys "
            "beneath versioned key-encryption keys, enabling seamless periodic rotation and instant "
            "cryptographic erasure of retired datasets without rewriting terabytes of ciphertext. "
            "Certificate transparency monitors continuously audit signed tree heads against gossiped "
            "consistency proofs to detect equivocating authorities and unauthorized leaf insertions "
            "before clients trust forged identity bindings across public TLS connections."
        ),
    ),
    (
        "information_theory",
        (
            "Shannon's source coding theorem identifies entropy as the fundamental lower bound on "
            "expected bits per symbol required for lossless compression of a stationary ergodic "
            "source. Entropy coders such as arithmetic coding and asymmetric numeral systems approach "
            "this limit within fractions of a bit by mapping entire message sequences onto fractional "
            "sub-intervals or integer state values proportional to empirical symbol probabilities. "
            "When exact reproduction is unnecessary, rate-distortion theory characterizes the minimum "
            "bit rate needed to keep expected distortion below a target threshold. For a memoryless "
            "Gaussian source under mean-squared error, reverse waterfilling assigns zero rate to "
            "low-variance components below a global Lagrangian level while allocating excess "
            "precision logarithmically to dominant spectral modes.\n\n"
            "Scalar quantization partitions the real line into disjoint intervals represented by "
            "reconstruction centroids. Uniform grids minimize hardware complexity but incur severe "
            "clipping or granularity loss when coordinates follow peaked heavy-tailed or Gaussian "
            "distributions. Lloyd-Max iteration alternates between setting decision thresholds at "
            "midpoints between adjacent centroids and moving each centroid to the conditional "
            "expectation of the probability density inside its cell. Under Panter-Dite high-rate "
            "assumptions, optimal companding allocates denser thresholds near the origin and wider "
            "intervals in rare tails, achieving roughly a four-point-three-five decibel SNR gain over "
            "uniform quantizers on Gaussian inputs at matched bit rate. Still, coordinate-wise "
            "outliers found in neural activations and transformer key-value tensors inflate dynamic "
            "range drastically.\n\n"
            "Randomized orthogonal preconditioning resolves coordinate concentration before scalar "
            "coding. Multiplying a vector by diagonal random sign flips followed by a Fast "
            "Walsh-Hadamard transform preserves exact Euclidean norms and inner products in O(d log "
            "d) additions while spreading sparse high-energy spikes evenly across all coordinates. By "
            "the central limit theorem, rotated entries converge tightly to an isotropic Gaussian "
            "marginal whose scale depends only on the vector norm, making zero-training Lloyd-Max "
            "codebooks near-optimal without fitting dataset-specific clusters. Asymmetric "
            "inner-product estimation scores an uncompressed query against compressed corpus keys "
            "directly in transform space, avoiding inverse transforms during lookup while pairing "
            "per-vector minimum-mean-squared-error rescaling factors to eliminate systematic "
            "shrinkage bias at ultra-low one-bit and two-bit compression budgets.\n\n"
            "On the noisy-channel side of Shannon's duality, capacity-achieving error-correcting "
            "codes approach reliable transmission limits by introducing sparse structured redundancy "
            "matched to channel error statistics. Low-density parity-check codes represent linear "
            "constraints via sparse bipartite Tanner graphs whose iterative belief-propagation "
            "decoders exchange soft log-likelihood ratios in linear time per iteration. Polar codes "
            "exploit channel polarization through recursive butterfly transforms identical in "
            "algebraic spirit to Hadamard rotations, separating synthetic sub-channels into nearly "
            "noiseless and nearly useless sets so frozen bits can clamp noisy coordinates "
            "deterministically. Rateless fountain codes generate arbitrary numbers of encoded parity "
            "packets on demand, enabling multicast receivers experiencing heterogeneous loss rates to "
            "reconstruct original blocks once slightly more than k distinct symbols arrive from any "
            "subset of senders."
        ),
    ),
    (
        "numerical_linear_algebra",
        (
            "Large-scale scientific simulations, inverse problems, and optimization loops frequently "
            "require solving sparse linear systems with millions of unknowns where dense Gaussian "
            "elimination would consume prohibitive memory and cubic time. Krylov subspace methods "
            "generate iterative approximations within the expanding span of repeated matrix-vector "
            "products applied to the initial residual. For symmetric positive definite operators, the "
            "conjugate gradient algorithm maintains orthogonal residuals and A-conjugate search "
            "directions using a short three-term recurrence, requiring only constant vector storage "
            "per iteration. In exact arithmetic convergence completes in at most n steps, while in "
            "floating-point practice iteration count scales with the square root of the spectral "
            "condition number, making clustered eigenvalues dramatically more desirable than wide "
            "spectral spreads spanning many decades.\n\n"
            "General non-symmetric systems lack short orthogonal recurrences and rely on methods such "
            "as GMRES or BiCGSTAB. GMRES builds an orthonormal Arnoldi basis explicitly via modified "
            "Gram-Schmidt and minimizes the Euclidean residual norm through small upper-Hessenberg "
            "least-squares problems updated incrementally with Givens rotations. Because basis "
            "storage grows linearly with iteration depth, restarted variants discard old basis "
            "vectors periodically at the risk of stagnation on highly non-normal operators. "
            "Preconditioning transforms the original system by an inexpensive approximate inverse "
            "that concentrates eigenvalues near unity. Incomplete LU factorizations drop fill-in "
            "entries outside the sparsity graph or below tolerance thresholds, whereas algebraic "
            "multigrid builds hierarchies of coarsened operators that eliminate high-frequency and "
            "smooth error modes simultaneously in near-linear wall-clock complexity.\n\n"
            "Low-rank spectral approximations complement direct solvers whenever data matrices "
            "exhibit rapid singular-value decay. Randomized SVD probes the range of a large matrix "
            "with a thin Gaussian sketch followed by one or two power iterations to sharpen "
            "singular-value separation, then extracts accurate dominant singular triplets via a small "
            "QR factorization and core SVD at a fraction of full decomposition cost. Random matrix "
            "theory bounds noise contamination via the Marchenko-Pastur bulk edge, separating genuine "
            "low-rank signal modes from isotropic sampling fluctuations. In mixed-precision hardware "
            "workflows, iterative refinement executes expensive factorizations in half or single "
            "precision while accumulating residuals in double precision to recover full backward "
            "stability and energy efficiency.\n\n"
            "Large-scale unconstrained and constrained optimization similarly depends on curvature "
            "conditioning to converge in few oracle evaluations. First-order gradient descent zigzags "
            "slowly across narrow ill-conditioned ravines, whereas quasi-Newton schemes such as "
            "L-BFGS approximate inverse Hessian action using a sliding history of secant displacement "
            "pairs without materializing dense quadratic matrices. Stochastic variance-reduced "
            "solvers stabilize noisy mini-batch gradients via periodic control variates, and proximal "
            "splitting handles nonsmooth L1 sparsity or box constraints cleanly by alternating smooth "
            "gradient steps with closed-form projection or soft-thresholding operators. Across modern "
            "accelerators, fusing matrix-vector updates, orthogonal butterfly sweeps, and scaling "
            "reductions minimizes off-chip memory traffic so arithmetic units remain saturated "
            "throughout long scientific simulations and inference passes."
        ),
    ),
    (
        "structural_biology_cryoem",
        (
            "Determining the three-dimensional atomic structure of macromolecular complexes "
            "illuminates how enzymes catalyze metabolic reactions, membrane channels gate ion flow, "
            "and viral surface proteins engage cellular receptors. Historically, X-ray "
            "crystallography provided sub-angstrom detail once purified samples formed ordered "
            "lattice crystals, though flexible multi-domain assemblies and detergent-solubilized "
            "membrane proteins often resisted crystallization altogether. Single-particle "
            "cryo-electron microscopy bypasses crystal packing by flash-freezing thin aqueous films "
            "in liquid ethane faster than ice crystals can nucleate, trapping thousands of individual "
            "complexes inside vitreous ice at random orientations while preserving native "
            "conformational ensembles.\n\n"
            "Direct electron detectors record high-frame-rate movie stacks at minimal electron dose "
            "to limit radiation damage, enabling motion-correction algorithms to align frame drift "
            "before summing micrographs. Low signal-to-noise projections must also be corrected for "
            "the microscope's contrast transfer function, which oscillates in spatial frequency due "
            "to objective lens defocus and spherical aberration. After automated particle picking "
            "extracts hundreds of thousands of noisy two-dimensional cutouts, unsupervised "
            "classification groups identical views and filters damaged or aggregated complexes. By "
            "the projection-slice theorem, the two-dimensional Fourier transform of each projection "
            "equals a central plane slicing through the three-dimensional Fourier volume of the "
            "molecule perpendicular to the imaging beam. Expectation-maximization refines Euler angle "
            "posteriors iteratively against evolving density maps, and gold-standard Fourier shell "
            "correlation between independent half-maps prevents overfitting noise into illusory "
            "high-resolution features.\n\n"
            "Deep neural structure predictors transformed structural biology by learning "
            "co-evolutionary residue distance patterns across massive multiple sequence alignments. "
            "Pair representations track pairwise geometric constraints enforced via triangular "
            "multiplicative updates so predicted bond lengths and spatial contacts satisfy physical "
            "triangle inequalities. Equivariant frame updates rotate and translate backbone rigid "
            "bodies directly in three-dimensional Euclidean space, yielding atomic coordinates paired "
            "with calibrated per-residue confidence scores. Combining predicted domain models with "
            "experimental cryo-EM density fitting, molecular dynamics flexible refinement, and "
            "microsecond simulation trajectories allows researchers to resolve transient allosteric "
            "states and guide rational small-molecule inhibitor design with far greater structural "
            "precision.\n\n"
            "Complementary biophysical assays validate static atomic snapshots under physiological "
            "solution conditions. Hydrogen-deuterium exchange mass spectrometry tracks backbone amide "
            "solvent exposure across time intervals to pinpoint flexible loops and ligand-induced "
            "stabilization patches without requiring crystal contacts. Surface plasmon resonance and "
            "isothermal titration calorimetry measure association kinetics, dissociation rates, and "
            "thermodynamic enthalpy-entropy balances that govern target residence time in vivo. "
            "Single-molecule fluorescence resonance energy transfer records real conformational "
            "switching trajectories of individual enzymes over milliseconds, uncovering rare "
            "catalytic intermediates masked by ensemble averaging in bulk spectroscopic experiments. "
            "Together, integrative modeling reconciles sparse experimental restraints with "
            "physics-based force fields to build falsifiable mechanistic hypotheses across crowded "
            "macromolecular cellular assemblies."
        ),
    ),
)

_NEEDLE_DEPTHS: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)


@dataclass
class CachedPrefillSample:
    """Frozen FP16 prefill KV tensors shared identically across all evaluated codecs."""

    sample_id: str
    domain: str
    prefill_len: int
    cont_ids: Any  # torch.Tensor (1, cont_len) on device
    first_logits: Any  # torch.Tensor (1, 1, vocab) on device
    k_layers: list[np.ndarray]  # 28 x (H, T, D) float16 numpy
    v_layers: list[np.ndarray]  # 28 x (H, T, D) float16 numpy
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Literally byte-packed uint8 KV-cache codecs (every header byte accounted)
# ---------------------------------------------------------------------------


def _pack_uniform_minmax(arr: np.ndarray, bits: int, axis: int) -> tuple[np.ndarray, int]:
    """Pack float32 tensor (H, T, D) via min-max uniform quantization along `axis`.

    Header stores exact FP16 (lo, hi) = 4 bytes per slice along the non-reduced axes.
    Returns (dequantized_float32, exact_total_bytes).
    """
    h, t, d = arr.shape
    lo = arr.min(axis=axis, keepdims=True).astype(np.float16)
    hi = arr.max(axis=axis, keepdims=True).astype(np.float16)
    lo_f = lo.astype(np.float32)
    hi_f = hi.astype(np.float32)
    sc = np.maximum(hi_f - lo_f, 1e-8)
    levels = (1 << bits) - 1
    q = np.clip(np.round((arr - lo_f) / sc * levels), 0, levels).astype(np.uint8)

    # Literally pack codes into contiguous uint8 payload and unpack strictly from bytes.
    flat_q = q.reshape(h, -1)
    payload_bytes = (flat_q.shape[1] * bits + 7) // 8
    packed = _bytes_from_bit_parts([_pack_nbits(flat_q, bits)], h, payload_bytes)
    assert packed.dtype == np.uint8 and packed.shape == (h, payload_bytes)
    header_bytes = int(lo.nbytes + hi.nbytes)
    total_bytes = int(packed.nbytes + header_bytes)

    bits_mat = _bits_from_packed_payload(packed)
    q_dec = _unpack_nbits(bits_mat, 0, flat_q.shape[1], bits).reshape(h, t, d).astype(np.float32)
    lo_d = lo.astype(np.float32)
    sc_d = np.maximum(hi.astype(np.float32) - lo_d, 1e-8)
    x_hat = lo_d + (q_dec / float(levels)) * sc_d
    return x_hat, total_bytes


def _pack_fwht_lloyd_max(
    arr: np.ndarray,
    bits: int,
    plan: FWHTPlan,
    *,
    center_channels: bool = False,
    beta: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Pack float32 tensor (H, T, D) via FWHT + Panter-Dite Gaussian Lloyd-Max + FP16 MMSE scale.

    Header bytes counted literally:
    - per-(head, token) FP16 MMSE scale: 2 * H * T bytes (half of min-max's 4 B/head/token)
    - optional per-(head, channel) FP16 mean mu: 2 * H * D bytes (half of KIVI's 4 B/head/channel)
    Returns (dequantized_float32, exact_total_bytes).
    """
    h, t, d = arr.shape
    c, th, _ = lloyd_max_gaussian(bits)
    c_s = (c * np.float32(beta)).astype(np.float32)
    th_s = (th * np.float32(beta)).astype(np.float32)

    out = np.empty_like(arr, dtype=np.float32)
    total_bytes = 0
    payload_bytes_per_row = (d * bits + 7) // 8

    for hi_idx in range(h):
        xh = arr[hi_idx]
        if center_channels:
            mu_h = xh.mean(axis=0, keepdims=True).astype(np.float16)
            mu_f = mu_h.astype(np.float32)
            xn = xh - mu_f
            ch_hdr_bytes = int(mu_h.nbytes)
        else:
            mu_f = None
            xn = xh
            ch_hdr_bytes = 0

        y = plan.forward(xn)
        norms = np.linalg.norm(y, axis=1, keepdims=True)
        yn = (y / np.maximum(norms, 1e-8)) * np.float32(np.sqrt(d))
        codes = _quantize_thresholds(yn, th_s, bits).astype(np.uint8)
        y_hat = c_s[codes] * np.float32(1.0 / np.sqrt(d))
        dot = np.sum(y * y_hat, axis=1)
        hn2 = np.sum(y_hat * y_hat, axis=1)
        sc_h = np.clip(dot / np.maximum(hn2, 1e-10), 0.0, 64.0).astype(np.float16)

        # Literally pack into uint8 payload + FP16 scale header, then unpack strictly from bytes.
        packed = _bytes_from_bit_parts([_pack_nbits(codes, bits)], t, payload_bytes_per_row)
        assert packed.dtype == np.uint8 and packed.shape == (t, payload_bytes_per_row)
        scale_hdr = sc_h.view(np.uint8).reshape(t, 2)
        total_bytes += int(packed.nbytes + scale_hdr.nbytes + ch_hdr_bytes)

        bits_mat = _bits_from_packed_payload(packed)
        codes_d = _unpack_nbits(bits_mat, 0, d, bits)
        sc_d = scale_hdr.copy().view(np.float16).reshape(t, 1).astype(np.float32)
        z_dec = (c_s[codes_d] * np.float32(1.0 / np.sqrt(d))) * sc_d
        xr = plan.inverse(z_dec)
        out[hi_idx] = (xr + mu_f) if mu_f is not None else xr

    return out, total_bytes


def compress_kv_layer(
    k_fp16: np.ndarray,
    v_fp16: np.ndarray,
    *,
    method: str,
    bits: int,
    layer_idx: int,
    seed: int = 20261222,
) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Compress one layer's (H, T, D) K and V tensors and verify cosine fidelity.

    Returns (k_hat_fp16, v_hat_fp16, total_layer_bytes, k_cosine_mean, v_cosine_mean).
    """
    k_f = k_fp16.astype(np.float32, copy=False)
    v_f = v_fp16.astype(np.float32, copy=False)
    if method == "fp16_oracle":
        return k_fp16.copy(), v_fp16.copy(), int(k_fp16.nbytes + v_fp16.nbytes), 1.0, 1.0

    if bits not in (1, 2, 4):
        raise ValueError(f"Unsupported KV-cache bit width {bits}; expected 1, 2, or 4")

    if method == "uniform_per_token":
        kh, bk = _pack_uniform_minmax(k_f, bits=bits, axis=-1)
        vh, bv = _pack_uniform_minmax(v_f, bits=bits, axis=-1)
    elif method == "kivi_per_channel_k":
        kh, bk = _pack_uniform_minmax(k_f, bits=bits, axis=1)
        vh, bv = _pack_uniform_minmax(v_f, bits=bits, axis=-1)
    elif method == "pinforge_raw_fwht_lm":
        plan_k = FWHTPlan.build(k_f.shape[-1], _FWHT_ROUNDS, seed=seed + layer_idx * 31)
        plan_v = FWHTPlan.build(v_f.shape[-1], _FWHT_ROUNDS, seed=seed + layer_idx * 31 + 1009)
        kh, bk = _pack_fwht_lloyd_max(k_f, bits=bits, plan=plan_k, center_channels=False)
        vh, bv = _pack_fwht_lloyd_max(v_f, bits=bits, plan=plan_v, center_channels=False)
    elif method == "pinforge_quasiquant_kv":
        plan_k = FWHTPlan.build(k_f.shape[-1], _FWHT_ROUNDS, seed=seed + layer_idx * 31)
        plan_v = FWHTPlan.build(v_f.shape[-1], _FWHT_ROUNDS, seed=seed + layer_idx * 31 + 1009)
        kh, bk = _pack_fwht_lloyd_max(k_f, bits=bits, plan=plan_k, center_channels=True)
        vh, bv = _pack_fwht_lloyd_max(v_f, bits=bits, plan=plan_v, center_channels=False)
    else:
        raise ValueError(f"Unknown KV-cache method: {method!r}")

    k_cos = _mean_vec_cosine(k_f, kh)
    v_cos = _mean_vec_cosine(v_f, vh)
    return kh.astype(np.float16), vh.astype(np.float16), int(bk + bv), k_cos, v_cos


def _mean_vec_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    cos = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
    return float(np.mean(cos))


# ---------------------------------------------------------------------------
# Passkey prompt builder (20 unique prompts, 5 depths, 512..1024 tokens)
# ---------------------------------------------------------------------------


def build_passkey_prompts(n_prompts: int = 20, seed: int = 20261222) -> list[dict[str, Any]]:
    """Construct diverse technical Needle-in-a-Haystack passkey prompts."""
    rng = np.random.default_rng(seed)
    paragraphs: list[str] = []
    for _, text in PUBLIC_PASSAGES:
        for para in text.split("\n\n"):
            p = " ".join(para.split())
            if len(p) > 200:
                paragraphs.append(p)

    prompts: list[dict[str, Any]] = []
    for i in range(n_prompts):
        depth = _NEEDLE_DEPTHS[i % len(_NEEDLE_DEPTHS)]
        passkey = f"{int(rng.integers(100000, 999999))}"
        # Pick 4 distinct technical paragraphs for ~650-850 tokens of non-repetitive haystack.
        order = rng.permutation(len(paragraphs))[:4]
        hay_paras = [paragraphs[int(idx)] for idx in order]
        haystack = "\n\n".join(hay_paras)
        # Split strictly on paragraph boundary closest to target depth.
        split_idx = max(1, min(len(hay_paras) - 1, int(round(depth * len(hay_paras)))))
        if depth <= 0.15:
            before = ""
            after = haystack
        elif depth >= 0.85:
            before = haystack
            after = ""
        else:
            before = "\n\n".join(hay_paras[:split_idx])
            after = "\n\n".join(hay_paras[split_idx:])
        needle = (
            f"IMPORTANT NOTE: The secret passkey code is {passkey}. "
            f"Remember that the secret passkey code is {passkey}."
        )
        parts = [p for p in (before, needle, after) if p]
        prompt = (
            "\n\n".join(parts)
            + "\n\nSummary check: According to the important note above, the secret passkey code is"
        )
        prompts.append(
            {
                "sample_id": f"passkey_{i:02d}",
                "depth_fraction": float(depth),
                "passkey": passkey,
                "prompt": prompt,
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# Hugging Face model loading & DynamicCache continuation / greedy decode
# ---------------------------------------------------------------------------


_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


def load_local_qwen(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    device: str | None = None,
) -> tuple[Any, Any, str]:
    """Load Qwen2.5-1.5B strictly offline (local_files_only=True) in FP16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    cache_key = f"{model_id}:{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()
    _MODEL_CACHE[cache_key] = (tok, model, device)
    return tok, model, device


def _extract_cache_layers(cache: Any) -> tuple[list[np.ndarray], list[np.ndarray]]:
    k_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            k_list.append(layer.keys[0].detach().cpu().numpy().copy())
            v_list.append(layer.values[0].detach().cpu().numpy().copy())
    else:
        for k_t, v_t in zip(cache.key_cache, cache.value_cache, strict=True):
            k_list.append(k_t[0].detach().cpu().numpy().copy())
            v_list.append(v_t[0].detach().cpu().numpy().copy())
    return k_list, v_list


def _build_dynamic_cache(
    k_layers: list[np.ndarray],
    v_layers: list[np.ndarray],
    device: str,
) -> Any:
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for l_idx, (k_np, v_np) in enumerate(zip(k_layers, v_layers, strict=True)):
        kt = torch.from_numpy(np.ascontiguousarray(k_np, dtype=np.float16))[None].to(device)
        vt = torch.from_numpy(np.ascontiguousarray(v_np, dtype=np.float16))[None].to(device)
        cache.update(kt, vt, l_idx)
    return cache


def _prefill_sample(
    tok: Any,
    model: Any,
    device: str,
    text: str,
    *,
    sample_id: str,
    domain: str,
    cont_tokens: int = 64,
    metadata: dict[str, Any] | None = None,
) -> CachedPrefillSample:
    import torch

    ids = tok(text, return_tensors="pt").input_ids.to(device)
    total_len = int(ids.shape[1])
    if cont_tokens > 0:
        prefill_len = total_len - cont_tokens
        if prefill_len < 64:
            raise ValueError(f"Passage {sample_id} too short ({total_len} tokens) for cont={cont_tokens}")
        pre_ids = ids[:, :prefill_len]
        cont_ids = ids[:, prefill_len:total_len]
    else:
        prefill_len = total_len
        pre_ids = ids
        cont_ids = None

    with torch.no_grad():
        p_out = model(pre_ids, use_cache=True)
    if device == "mps":
        torch.mps.synchronize()
    k_layers, v_layers = _extract_cache_layers(p_out.past_key_values)
    first_logits = p_out.logits[:, -1:, :].detach().clone()
    return CachedPrefillSample(
        sample_id=sample_id,
        domain=domain,
        prefill_len=prefill_len,
        cont_ids=cont_ids,
        first_logits=first_logits,
        k_layers=k_layers,
        v_layers=v_layers,
        metadata=dict(metadata or {}),
    )


def _compress_sample_cache(
    sample: CachedPrefillSample,
    *,
    method: str,
    bits: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], int, float, float]:
    kh_all: list[np.ndarray] = []
    vh_all: list[np.ndarray] = []
    total_bytes = 0
    k_cos_list: list[float] = []
    v_cos_list: list[float] = []
    for l_idx in range(len(sample.k_layers)):
        kh, vh, lb, kc, vc = compress_kv_layer(
            sample.k_layers[l_idx],
            sample.v_layers[l_idx],
            method=method,
            bits=bits,
            layer_idx=l_idx,
            seed=seed,
        )
        kh_all.append(kh)
        vh_all.append(vh)
        total_bytes += lb
        k_cos_list.append(kc)
        v_cos_list.append(vc)
    return kh_all, vh_all, total_bytes, float(np.mean(k_cos_list)), float(np.mean(v_cos_list))


def _eval_continuation_logits(
    model: Any,
    device: str,
    sample: CachedPrefillSample,
    k_layers: list[np.ndarray],
    v_layers: list[np.ndarray],
) -> tuple[np.ndarray, Any]:
    """Run continuation forward pass over compressed cache; return per-token NLL and float32 logits."""
    import torch

    cache = _build_dynamic_cache(k_layers, v_layers, device)
    with torch.no_grad():
        c_out = model(sample.cont_ids, past_key_values=cache, use_cache=True)
    if device == "mps":
        torch.mps.synchronize()
    logits = torch.cat([sample.first_logits, c_out.logits[:, :-1, :]], dim=1)[0].float()
    targets = sample.cont_ids[0]
    per_tok_nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    return per_tok_nll.detach().cpu().numpy().astype(np.float64), logits.detach().cpu()


def _decode_passkey_greedy(
    tok: Any,
    model: Any,
    device: str,
    sample: CachedPrefillSample,
    k_layers: list[np.ndarray],
    v_layers: list[np.ndarray],
    *,
    max_new_tokens: int = 10,
) -> tuple[str, bool]:
    """Greedy-decode max_new_tokens from compressed prefill cache and check exact 6-digit passkey."""
    import torch

    cache = _build_dynamic_cache(k_layers, v_layers, device)
    next_tok = torch.argmax(sample.first_logits[0, -1], dim=-1).view(1, 1)
    generated: list[int] = [int(next_tok.item())]
    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            out = model(next_tok, past_key_values=cache, use_cache=True)
            next_tok = torch.argmax(out.logits[0, -1], dim=-1).view(1, 1)
            tid = int(next_tok.item())
            generated.append(tid)
            if tid == tok.eos_token_id:
                break
    text = tok.decode(generated, skip_special_tokens=True)
    target = str(sample.metadata["passkey"])
    digits = _DIGIT6_RE.findall(text)
    hit = target in digits or target in text
    return text, hit


# ---------------------------------------------------------------------------
# Statistical tests (Wilcoxon signed-rank & exact binomial McNemar)
# ---------------------------------------------------------------------------


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0 or np.allclose(diff, 0.0):
        return 1.0
    res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(res.pvalue)


def _exact_mcnemar(hits_a: list[int], hits_b: list[int]) -> tuple[int, int, float]:
    n10 = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 0 and b == 1)
    disc = n10 + n01
    if disc == 0:
        return 0, 0, 1.0
    p = float(stats.binomtest(n10, disc, 0.5, alternative="two-sided").pvalue)
    return n10, n01, p


# ---------------------------------------------------------------------------
# Full benchmark runner + fast live Web Studio demo
# ---------------------------------------------------------------------------


METHODS_ORDERED: tuple[str, ...] = (
    "uniform_per_token",
    "kivi_per_channel_k",
    "pinforge_raw_fwht_lm",
    "pinforge_quasiquant_kv",
)


def run_qwen_kvcache_benchmark(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    bit_widths: tuple[int, ...] = (4, 2, 1),
    passkey_bit_widths: tuple[int, ...] = (4, 2),
    n_passages: int = 8,
    n_passkey: int = 20,
    cont_tokens: int = 64,
    seed: int = 20261222,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full paired real Qwen2.5-1.5B KV-cache compression & passkey evaluation."""
    import torch

    t_start = time.perf_counter()
    tok, model, device = load_local_qwen(model_id)
    cfg = model.config
    arch = {
        "model_id": model_id,
        "architecture": str(cfg.architectures[0]) if cfg.architectures else "unknown",
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
        "kv_dim_per_token_layer": int(
            cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads)
        ),
        "device": device,
        "dtype": "float16",
        "local_files_only": True,
    }

    # Prefill all passages once in exact FP16.
    passages = PUBLIC_PASSAGES[:n_passages]
    passage_samples: list[CachedPrefillSample] = []
    ref_nll_per_sample: list[np.ndarray] = []
    ref_logits_per_sample: list[Any] = []
    fp16_total_bytes = 0
    fp16_tokens_total = 0

    for domain, text in passages:
        s = _prefill_sample(
            tok, model, device, text, sample_id=domain, domain=domain, cont_tokens=cont_tokens
        )
        nll_fp16, logits_fp16 = _eval_continuation_logits(model, device, s, s.k_layers, s.v_layers)
        fp16_bytes_s = sum(int(k.nbytes + v.nbytes) for k, v in zip(s.k_layers, s.v_layers, strict=True))
        fp16_total_bytes += fp16_bytes_s
        fp16_tokens_total += s.prefill_len
        passage_samples.append(s)
        ref_nll_per_sample.append(nll_fp16)
        ref_logits_per_sample.append(logits_fp16)
        if verbose:
            print(
                f"  prefill {domain:24s} pre={s.prefill_len:4d} tok "
                f"FP16_PPL={math.exp(float(np.mean(nll_fp16))):6.3f}",
                flush=True,
            )

    # Layer-0..27 structural diagnostics (static per-channel mean energy fraction).
    k_mean_fracs = []
    v_mean_fracs = []
    for l_idx in range(arch["num_hidden_layers"]):
        km = []
        vm = []
        for s in passage_samples[:2]:
            kf = s.k_layers[l_idx].astype(np.float32)
            vf = s.v_layers[l_idx].astype(np.float32)
            km.append(float((kf.mean(axis=1) ** 2).sum() / max((kf**2).mean(axis=1).sum(), 1e-12)))
            vm.append(float((vf.mean(axis=1) ** 2).sum() / max((vf**2).mean(axis=1).sum(), 1e-12)))
        k_mean_fracs.append(float(np.mean(km)))
        v_mean_fracs.append(float(np.mean(vm)))

    fp16_tok_nll = np.concatenate(ref_nll_per_sample)
    fp16_pass_nll = np.asarray([float(np.mean(x)) for x in ref_nll_per_sample], dtype=np.float64)
    fp16_ppl_mean_nll = float(math.exp(float(np.mean(fp16_tok_nll))))
    fp16_summary = {
        "n_passages": len(passage_samples),
        "n_cont_tokens_total": int(len(fp16_tok_nll)),
        "mean_prefill_tokens": round(float(fp16_tokens_total / len(passage_samples)), 2),
        "mean_nll": round(float(np.mean(fp16_tok_nll)), 6),
        "ppl": round(fp16_ppl_mean_nll, 4),
        "total_kv_mb_across_passages": round(fp16_total_bytes / (1024 * 1024), 4),
        "mean_kv_mb_per_passage": round(fp16_total_bytes / len(passage_samples) / (1024 * 1024), 4),
        "effective_bits_per_dim": 16.0,
        "compression_ratio_vs_fp16": 1.0,
    }

    # Evaluate every (bit_width, method) on the exact same frozen FP16 prefill caches.
    perplexity_results: dict[str, Any] = {}
    for bits in bit_widths:
        ratio_lbl = f"{16 // bits}x_{bits}bit"
        raw_per_method: dict[str, dict[str, Any]] = {}
        method_summaries: dict[str, Any] = {}
        for method in METHODS_ORDERED:
            tok_nlls: list[np.ndarray] = []
            tok_kls: list[np.ndarray] = []
            pass_nlls: list[float] = []
            pass_kls: list[float] = []
            pass_kcos: list[float] = []
            pass_vcos: list[float] = []
            total_bytes_m = 0

            for idx_s, s in enumerate(passage_samples):
                kh, vh, sb, kc, vc = _compress_sample_cache(s, method=method, bits=bits, seed=seed)
                nll_q, logits_q = _eval_continuation_logits(model, device, s, kh, vh)
                log_q = torch.log_softmax(logits_q, dim=-1)
                p_ref = torch.softmax(ref_logits_per_sample[idx_s], dim=-1)
                kl_vec = torch.clamp(
                    torch.sum(
                        p_ref * (torch.log_softmax(ref_logits_per_sample[idx_s], dim=-1) - log_q),
                        dim=-1,
                    ),
                    min=0.0,
                ).numpy().astype(np.float64)

                tok_nlls.append(nll_q)
                tok_kls.append(kl_vec)
                pass_nlls.append(float(np.mean(nll_q)))
                pass_kls.append(float(np.mean(kl_vec)))
                pass_kcos.append(kc)
                pass_vcos.append(vc)
                total_bytes_m += sb

            all_nll = np.concatenate(tok_nlls)
            all_kl = np.concatenate(tok_kls)
            mean_nll = float(np.mean(all_nll))
            ppl = float(math.exp(min(mean_nll, 30.0)))
            eff_bpd = (total_bytes_m * 8.0) / (fp16_total_bytes / 2.0)
            ratio_eff = fp16_total_bytes / float(total_bytes_m)
            raw_per_method[method] = {
                "tok_nll": all_nll,
                "tok_kl": all_kl,
                "pass_nll": np.asarray(pass_nlls, dtype=np.float64),
                "pass_kl": np.asarray(pass_kls, dtype=np.float64),
                "pass_kcos": np.asarray(pass_kcos, dtype=np.float64),
                "pass_vcos": np.asarray(pass_vcos, dtype=np.float64),
            }
            method_summaries[method] = {
                "nominal_bits_per_dim": float(bits),
                "effective_bits_per_dim": round(float(eff_bpd), 4),
                "total_kv_mb_across_passages": round(total_bytes_m / (1024 * 1024), 4),
                "mean_kv_mb_per_passage": round(total_bytes_m / len(passage_samples) / (1024 * 1024), 4),
                "compression_ratio_vs_fp16": round(float(ratio_eff), 4),
                "mean_nll": round(mean_nll, 6),
                "ppl": round(ppl, 4),
                "delta_ppl_vs_fp16": round(ppl - fp16_ppl_mean_nll, 4),
                "mean_kl_vs_fp16": round(float(np.mean(all_kl)), 6),
                "mean_k_cosine": round(float(np.mean(pass_kcos)), 6),
                "mean_v_cosine": round(float(np.mean(pass_vcos)), 6),
                "per_passage_ppl": [round(float(math.exp(min(v, 30.0))), 4) for v in pass_nlls],
                "per_passage_kl": [round(float(v), 6) for v in pass_kls],
            }

        # Paired Wilcoxon significance vs PinForge-QuasiQuant (passage-level n=8 AND token-level n=512).
        pf_raw = raw_per_method["pinforge_quasiquant_kv"]
        for method in METHODS_ORDERED:
            if method == "pinforge_quasiquant_kv":
                continue
            bm = raw_per_method[method]
            method_summaries[method]["vs_pinforge_wilcoxon_p_nll_passages"] = _safe_wilcoxon(
                pf_raw["pass_nll"], bm["pass_nll"]
            )
            method_summaries[method]["vs_pinforge_wilcoxon_p_kl_passages"] = _safe_wilcoxon(
                pf_raw["pass_kl"], bm["pass_kl"]
            )
            method_summaries[method]["vs_pinforge_wilcoxon_p_nll_tokens"] = _safe_wilcoxon(
                pf_raw["tok_nll"], bm["tok_nll"]
            )
            method_summaries[method]["vs_pinforge_wilcoxon_p_kl_tokens"] = _safe_wilcoxon(
                pf_raw["tok_kl"], bm["tok_kl"]
            )
            method_summaries[method]["vs_pinforge_wilcoxon_p_kcos_passages"] = _safe_wilcoxon(
                pf_raw["pass_kcos"], bm["pass_kcos"]
            )
            method_summaries[method]["vs_pinforge_wilcoxon_p_vcos_passages"] = _safe_wilcoxon(
                pf_raw["pass_vcos"], bm["pass_vcos"]
            )

        perplexity_results[ratio_lbl] = method_summaries
        if verbose:
            print(f"\n[Perplexity / KL @ {ratio_lbl}] (FP16 oracle PPL={fp16_ppl_mean_nll:.4f})", flush=True)
            for m in METHODS_ORDERED:
                ms = method_summaries[m]
                p_kl = ms.get("vs_pinforge_wilcoxon_p_kl_tokens", None)
                ps = "-" if p_kl is None else f"{p_kl:.2e}"
                print(
                    f"  {m:24s} bpd={ms['effective_bits_per_dim']:5.3f} "
                    f"ratio={ms['compression_ratio_vs_fp16']:5.2f}x "
                    f"PPL={ms['ppl']:10.4f} KL={ms['mean_kl_vs_fp16']:8.5f} "
                    f"Kcos={ms['mean_k_cosine']:.4f} Vcos={ms['mean_v_cosine']:.4f} p(KL_tok)={ps}",
                    flush=True,
                )

    # Needle-in-a-Haystack 6-digit passkey retrieval (20 unique prompts across 5 depths).
    passkey_specs = build_passkey_prompts(n_prompts=n_passkey, seed=seed)
    passkey_samples: list[CachedPrefillSample] = []
    fp16_pk_hits: list[int] = []
    pk_prefill_lens: list[int] = []
    for ps in passkey_specs:
        s = _prefill_sample(
            tok,
            model,
            device,
            ps["prompt"],
            sample_id=ps["sample_id"],
            domain="passkey",
            cont_tokens=0,
            metadata={"passkey": ps["passkey"], "depth_fraction": ps["depth_fraction"]},
        )
        _, hit = _decode_passkey_greedy(tok, model, device, s, s.k_layers, s.v_layers)
        passkey_samples.append(s)
        fp16_pk_hits.append(1 if hit else 0)
        pk_prefill_lens.append(s.prefill_len)
    if verbose:
        print(
            f"\n[Passkey NIAH] {len(passkey_samples)} prompts "
            f"(len {min(pk_prefill_lens)}..{max(pk_prefill_lens)} tok) | "
            f"FP16 oracle: {sum(fp16_pk_hits)}/{len(fp16_pk_hits)}",
            flush=True,
        )

    passkey_results: dict[str, Any] = {
        "n_prompts": len(passkey_samples),
        "min_prompt_tokens": int(min(pk_prefill_lens)),
        "max_prompt_tokens": int(max(pk_prefill_lens)),
        "mean_prompt_tokens": round(float(np.mean(pk_prefill_lens)), 2),
        "depths": list(_NEEDLE_DEPTHS),
        "fp16_oracle": {
            "exact_hits": int(sum(fp16_pk_hits)),
            "accuracy": round(float(np.mean(fp16_pk_hits)), 4),
            "hits_per_prompt": fp16_pk_hits,
        },
    }
    for bits in passkey_bit_widths:
        ratio_lbl = f"{16 // bits}x_{bits}bit"
        hits_map: dict[str, list[int]] = {}
        entry: dict[str, Any] = {}
        for method in METHODS_ORDERED:
            mh: list[int] = []
            by_depth: dict[str, list[int]] = {f"{int(d * 100)}pct": [] for d in _NEEDLE_DEPTHS}
            for s in passkey_samples:
                kh, vh, _, _, _ = _compress_sample_cache(s, method=method, bits=bits, seed=seed)
                _, hit = _decode_passkey_greedy(tok, model, device, s, kh, vh)
                h_int = 1 if hit else 0
                mh.append(h_int)
                by_depth[f"{int(s.metadata['depth_fraction'] * 100)}pct"].append(h_int)
            hits_map[method] = mh
            entry[method] = {
                "exact_hits": int(sum(mh)),
                "accuracy": round(float(np.mean(mh)), 4),
                "accuracy_by_depth": {
                    dk: f"{sum(dv)}/{len(dv)}" for dk, dv in by_depth.items()
                },
                "hits_per_prompt": mh,
            }
        pf_h = hits_map["pinforge_quasiquant_kv"]
        for method in METHODS_ORDERED:
            if method == "pinforge_quasiquant_kv":
                continue
            n10, n01, p_mc = _exact_mcnemar(pf_h, hits_map[method])
            entry[method]["vs_pinforge_mcnemar_n10"] = n10
            entry[method]["vs_pinforge_mcnemar_n01"] = n01
            entry[method]["vs_pinforge_mcnemar_p"] = p_mc
        passkey_results[ratio_lbl] = entry
        if verbose:
            print(f"  [Passkey @ {ratio_lbl}]", flush=True)
            for m in METHODS_ORDERED:
                e = entry[m]
                pm = e.get("vs_pinforge_mcnemar_p", None)
                ps = "-" if pm is None else f"{pm:.4f}"
                print(
                    f"    {m:24s} {e['exact_hits']:2d}/{len(passkey_samples)} "
                    f"({e['accuracy'] * 100:5.1f}%) p_mcnemar={ps}",
                    flush=True,
                )

    return {
        "model": arch,
        "diagnostics": {
            "k_layer0_mean_energy_frac": round(k_mean_fracs[0], 4),
            "k_layer_mean_energy_median": round(float(np.median(k_mean_fracs)), 4),
            "v_layer0_mean_energy_frac": round(v_mean_fracs[0], 4),
            "v_layer_mean_energy_median": round(float(np.median(v_mean_fracs)), 4),
            "k_mean_energy_by_layer": [round(x, 4) for x in k_mean_fracs],
            "note": (
                "Layer 0 keys in Qwen2.5-1.5B exhibit extreme static DC channel bias, "
                "which KIVI handles via per-channel min/max (4 B/head/ch) and PinForge-QuasiQuant "
                "removes via prompt-local per-channel FP16 mean subtraction (2 B/head/ch)."
            ),
        },
        "fp16_oracle": fp16_summary,
        "perplexity_and_kl": perplexity_results,
        "passkey_niah": passkey_results,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "fp16_pass_nll_mean": round(float(np.mean(fp16_pass_nll)), 6),
    }


def run_live_kv_demo(
    bits: int = 2,
    *,
    seed: int = 20261222,
    cont_tokens: int = 32,
) -> dict[str, Any]:
    """Fast live Qwen2.5-1.5B KV-cache demo across all 28 layers for PinForge Studio v1.1.0."""
    import torch

    if bits not in (1, 2, 4):
        raise ValueError(f"bits must be 1, 2, or 4; got {bits}")
    t0 = time.perf_counter()
    tok, model, device = load_local_qwen(DEFAULT_MODEL_ID)
    domain, text = PUBLIC_PASSAGES[0]
    sample = _prefill_sample(
        tok, model, device, text, sample_id=domain, domain=domain, cont_tokens=cont_tokens
    )
    nll_ref, logits_ref = _eval_continuation_logits(model, device, sample, sample.k_layers, sample.v_layers)
    fp16_ppl = float(math.exp(float(np.mean(nll_ref))))
    fp16_bytes = sum(int(k.nbytes + v.nbytes) for k, v in zip(sample.k_layers, sample.v_layers, strict=True))

    rows: list[dict[str, Any]] = [
        {
            "method": "fp16_oracle",
            "effective_bits_per_dim": 16.0,
            "compression_ratio_vs_fp16": 1.0,
            "kv_mb": round(fp16_bytes / (1024 * 1024), 4),
            "ppl": round(fp16_ppl, 4),
            "delta_ppl": 0.0,
            "kl_vs_fp16": 0.0,
            "k_cosine": 1.0,
            "v_cosine": 1.0,
        }
    ]
    p_ref = torch.softmax(logits_ref, dim=-1)
    log_ref = torch.log_softmax(logits_ref, dim=-1)
    for method in METHODS_ORDERED:
        kh, vh, nb, kc, vc = _compress_sample_cache(sample, method=method, bits=bits, seed=seed)
        nll_q, logits_q = _eval_continuation_logits(model, device, sample, kh, vh)
        log_q = torch.log_softmax(logits_q, dim=-1)
        kl = float(torch.clamp(torch.sum(p_ref * (log_ref - log_q), dim=-1), min=0.0).mean().item())
        ppl_q = float(math.exp(min(float(np.mean(nll_q)), 30.0)))
        eff_bpd = (nb * 8.0) / (fp16_bytes / 2.0)
        rows.append(
            {
                "method": method,
                "effective_bits_per_dim": round(eff_bpd, 4),
                "compression_ratio_vs_fp16": round(fp16_bytes / float(nb), 4),
                "kv_mb": round(nb / (1024 * 1024), 4),
                "ppl": round(ppl_q, 4),
                "delta_ppl": round(ppl_q - fp16_ppl, 4),
                "kl_vs_fp16": round(kl, 6),
                "k_cosine": round(kc, 5),
                "v_cosine": round(vc, 5),
            }
        )

    return {
        "model_id": DEFAULT_MODEL_ID,
        "device": device,
        "bits": int(bits),
        "prefill_tokens": sample.prefill_len,
        "cont_tokens": cont_tokens,
        "num_layers": len(sample.k_layers),
        "results": rows,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


__all__ = [
    "DEFAULT_MODEL_ID",
    "METHODS_ORDERED",
    "PUBLIC_PASSAGES",
    "build_passkey_prompts",
    "compress_kv_layer",
    "load_local_qwen",
    "run_live_kv_demo",
    "run_qwen_kvcache_benchmark",
]
