clear; close all; clc;

load vqeqc.mat


global cost_log iterLogger cost_func_global
cost_log = [];        
iterLogger = 0;       
cost_func_global = []; 

%% Problem setup
close all
dim = 2;
twophoton = "T";
numParticles = 2;
numMeasurements = 4*nchoosek(dim,2) + dim;

T = ProduceProjectionsmat(dim, twophoton);
T = double(T);

TestState = reshape((eye((dim))), [dim^numParticles, 1]);
Testrho = kron(TestState, TestState');
rhoflat = reshape(Testrho, [(dim^numParticles)^2, 1]);

 Measurements = (T * rhoflat);
M = Measurements;

%% Uncomment to handle experimental data

   %  Input_exp=readmatrix('/Users/mwezikoni/Downloads/nonlocal_test_23.xlsx');
   % Input_exp=readmatrix("QST_DATA_2D.xls");
 % Measurement_exp=inter(Input_exp);
 % M=Measurement_exp(:);
%% Visualisation
[MeasurementsFor_Disp, DensityMat_For_Disp] = MatricesForplots(M, rhoflat, dim, numMeasurements, vqeqc);
%% Sets up Ising hamiltonian

colorbar
Linear    = -real(T' * M + (M' * T)');
Quadratic = real(T' * T);
constant  = real(M' * M);

[pauli_terms_cell, coefficients] = compute_pauli_terms(T, M);
coefficients = real(coefficients);
offset_value = coefficients(end);
pauli_terms_cell = pauli_terms_cell(1:end-1);
coefficients = coefficients(1:end-1);

num_qubits = length(pauli_terms_cell{1});
fprintf('Number of qubits (Pauli-string length): %d\n', num_qubits);

hamiltonian.ops = pauli_terms_cell;    
hamiltonian.coeffs = coefficients;
hamiltonian.offset = offset_value;

%% Ansatz Setup

 circuit.reps = 3;
% circuit.reps = 1;
circuit.entanglement = "   ";
circuit.number_qubits = num_qubits;
circuit.num_parameters = (circuit.reps + 1) * circuit.number_qubits;
circuit.rotation_blocks = ["rz","ry","rz"];
% circuit.rotation_blocks = ["ry"];
%% Optimization execution

arg.hamiltonian = hamiltonian;
arg.circuit = circuit;

cost_func = @(theta) cost_function_local(theta, arg);

cost_func_global = cost_func;

x0 = ones(circuit.num_parameters, 1) * 1;

max_iter = 500;
lower_bound = repmat(-2*pi, circuit.num_parameters, 1);
upper_bound = repmat( 2*pi, circuit.num_parameters, 1);

opts = optimoptions("surrogateopt", ...
    "MaxFunctionEvaluations", max_iter, ...
    "InitialPoints", x0, ...
    "ConstraintTolerance",1e-03, ...
    "PlotFcn","surrogateoptplot", ...
    "OutputFcn", @log_output);

rng default;
[angles, minEnergy] = surrogateopt(cost_func, lower_bound, upper_bound, opts);

fprintf('Optimization finished. Min energy = %.6f\n', minEnergy);

fig = findall(0, 'Type', 'Figure', 'Name', 'Optimization Plot');
if ~isempty(fig)
    ax = findall(fig, 'Type', 'Axes');
    set(ax, 'FontSize', 14);
end

%% Builds final ansatz circuit and simulate
ansatz = Twolocalsim(circuit, angles);

figure;
plot(ansatz);
title('Final Optimized Ansatz Circuit');

sim_res_final = simulate(ansatz);
[psi_final, basis_final] = extract_statevector(sim_res_final);
%% Visualises bitsring distribution and extract solution state
bitstrings=convertStringsToChars(basis_final);
counts=psi_final;

probs = abs(psi_final).^2;
[~, idx_max] = max(probs);
bitstring_max = basis_final(idx_max);

 fprintf('Most probable bitstring: %s (Index: %d)\n', (bitstring_max), idx_max);

left_idx  = max(1, idx_max - 5);
right_idx = min(length(probs), idx_max + 5);

range_idx = left_idx:right_idx;
range_probs = probs(range_idx);
range_states = basis_final(range_idx);

fprintf('\nFive left and right (original order):\n');
for k = 1:length(range_idx)
    fprintf('%s : %.4g\n', range_states(k), range_probs(k));
end

figure;
bar(range_probs);
yticks([0 1])
ylim([0 1])
yticklabels({0, 1})
set(gca, 'XTickLabel', range_states, 'XTick', 1:length(range_states));

xlabel('Bitstring');
ylabel('Probability');
title(sprintf('Bitstring distribution', idx_max));
xtickangle(45);
set(gca,"FontSize",12)
%% 
 
num_bitstrings = length(bitstrings);
num_qubits = length(bitstrings{1}) - 0; 
bitvecs = zeros(num_bitstrings, num_qubits);
for k = 1:num_bitstrings
    str = char(bitstrings{k});
    str = str(1:end); 
    bitvecs(k,:) = str - '0'; 
end

probs = counts / sum(counts);

weighted_sum = probs'*bitvecs; 

close all
figure
num2d=reshape((weighted_sum),[4 4])
 rho=(num2d'*num2d)/trace(num2d'*num2d);
b=bar3(rho)
colormap(vqeqc)
grid off
axis tight
for k = 1:length(b)
 b(k).CData = b(k).ZData;
 b(k).FaceColor = 'interp';
end
grid off
set(gca,'XTick',[], 'YTick', [])
    

   labels = { ...
    '|{-1}, {-1}⟩', '|{-1}, {1}⟩', ...
    '|{-1}, {1}⟩', '|{1}, {1}⟩', ...
    '|{1}, {-1}⟩', '|{1}, {1}⟩', ...
    '|{-1}, {-1}⟩', '|{-1}, {1}⟩'};

    set(gca, 'XTickLabel', labels, 'XTick', 1:4);
    set(gca, 'YTickLabel', labels, 'YTick', 1:4);
    xtickangle(45)
    set(gca, 'FontSize', 48)

    zmin = 0;
    zmax = round(max(abs(rho(:))),1);
    zticks([zmin 0.5])
    zticklabels({'0', sprintf('%.2f', 0.5)})
    set(gca, 'FontSize', 20);
    
function [pauli_terms, coefficients] = compute_pauli_terms(T, M)
    TTT = T'*T;
    TM = T'*M;
    N = size(T, 2);

    coefficients = [];
    pauli_terms = {};

    for i = 1:N
        for j = i+1:N
            J_ij = 0.25 * TTT(i,j);
            if J_ij ~= 0
                coefficients = [coefficients; J_ij];
                term = generate_pauli_string(i, j, N);
                pauli_terms{end+1} = term;
            end
        end
    end

    for i = 1:N
        h_i = -0.5 * sum(TTT(i,:)) + TM(i);
        if h_i ~= 0
            coefficients = [coefficients; h_i];
            term = generate_pauli_string(i, 0, N);
            pauli_terms{end+1} = term;
        end
    end

    offset = (0.25 * sum(sum(TTT))) + M'*M - sum(T'*M);
    coefficients = [coefficients; offset];
    pauli_terms{end+1} = generate_pauli_string(0, 0, N);
end

function term = generate_pauli_string(i, j, N)
    term = repmat('I', 1, N);
    if i == 0 && j == 0
        return;
    elseif j == 0
        term(i) = 'Z';
    else
        term(i) = 'Z';
        term(j) = 'Z';
    end
end

function [Ary]=strconvert(bitstring_data)
    sz = size(bitstring_data);
    if sz(1)==1
        sol = convertStringsToChars(bitstring_data);
        Ary = zeros(length(sol)-1,1);
        for k=1:length(Ary)
            Ary(k)=str2num(sol(k+1)); 
        end
        l = sqrt(length(sol)-1);
        imagesc(Ary)
    else
        for r=1:sz(1)
            Res = bitstring_data(r,:);
            sol = convertStringsToChars(Res);
            Ary = zeros(length(sol)-1,1);
            for k=1:length(Ary)
                Ary(k)=str2num(sol(k+1)); 
            end
            l=sqrt(length(sol)-1);
            subplot(sz(1),1,r)
            imagesc(Ary)
        end
    end
end

function T = ProduceProjectionsmat(dim, twophoton)
    Basis = eye(dim);
    c=1;
    for k = 1:dim
        State = Basis(:, k);
        Projjsinglephoton{c} = vpa(kron(State, conj(transpose(State))));
        c=c+1;
    end

    for k = 1:dim
        j = k+1;
        while j<=dim
            for al =  [1, 1i, -1, -1i]
                State = vpa((Basis(:, k) + al*Basis(:, j)) ./ (sqrt(2)));
                Projjsinglephoton{c} = vpa(kron(State, State'));
                c = c+1;
            end
            j = j+1;
        end
    end

    numMeasureSinglePhoton = 4*nchoosek(dim, 2) + dim;
    T = [];

    if twophoton == "T"
        for j = 1 : numMeasureSinglePhoton
            ProjPhoton1 = Projjsinglephoton{j};
            for k = 1 : numMeasureSinglePhoton
                ProjPhoton2 = Projjsinglephoton{k};
                Proj12 = vpa(kron(ProjPhoton1, ProjPhoton2));
                T = [T, reshape(Proj12, [dim^4, 1])];
            end
        end
    else
        for j = 1 : numMeasureSinglePhoton
           T= [T,reshape(Projjsinglephoton{j}, [dim^2, 1])];
        end
    end
    T = T';
end

function [MeasurementsFor_Disp, DensityMat_For_Disp] = MatricesForplots(Measurements, rhoflat, dim, numMeasurements, vqeqc)
    MeasurementsFor_Disp = reshape(Measurements, [numMeasurements, numMeasurements]);
    DensityMat_For_Disp = reshape(rhoflat, [dim^2, dim^2]);

    figure
    imagesc(DensityMat_For_Disp)
    colormap(vqeqc)
    axis off tight

    figure
    imagesc(MeasurementsFor_Disp)
    colormap(vqeqc)
    axis off tight
end

function C = inter(A)
    max_val = max(A(:));
    B = A - 0*(max_val);
    B(B<0)=0;
    max_val = max(B(:));
    min_val = min(B(:));
    C = (B - min_val) / (max_val - min_val);
end

function M = pauli_string_to_matrix(pauli_str)
    M = 1;
    for idx = 1:length(pauli_str)
        switch pauli_str(idx)
            case 'I'
                op = speye(2);
            case 'X'
                op = sparse([0 1; 1 0]);
            case 'Y'
                op = sparse([0 -1i; 1i 0]);
            case 'Z'
                op = sparse([1 0; 0 -1]);
        end
        M = kron(M, op);
    end
end

function [psi, basis] = extract_statevector(sim_result)
    basis = [];
    psi = [];
    if isstruct(sim_result)
        if isfield(sim_result, 'Amplitudes'), psi = sim_result.Amplitudes; end
        if isfield(sim_result, 'BasisStates'), basis = sim_result.BasisStates; end
    elseif isobject(sim_result)
        try psi = sim_result.Amplitudes; end
        try basis = sim_result.BasisStates; end
    end
    if isempty(psi)
        error('Could not find Amplitudes in simulate() result. Inspect sim_result.');
    end
end

function psi_out = apply_pauli_string_to_state(pauli_str, psi)
    n = length(pauli_str);
    psi_nd = reshape(psi, repmat(2,1,n));
    for q = 1:n
        p = pauli_str(q);
        if p == 'I', continue; end
        switch p
            case 'X', op = [0 1; 1 0];
            case 'Y', op = [0 -1i; 1i 0];
            case 'Z', op = [1 0; 0 -1];
            otherwise, error('Unknown Pauli %s', p);
        end
        perm = [q, setdiff(1:n,q)];
        tmp = permute(psi_nd, perm);
        tmp = reshape(tmp, 2, []);
        tmp = op * tmp;
        tmp = reshape(tmp, [2, repmat(2,1,n-1)]);
        psi_nd = ipermute(tmp, perm);
    end
    psi_out = psi_nd(:);
end


function energy = cost_function_local(parameters, arg)
    qc = Twolocalsim(arg.circuit, parameters);
    sim_res = simulate(qc);
    [psi, ~] = extract_statevector(sim_res);

    energy = 0;
    for j = 1:length(arg.hamiltonian.ops)
        pauli_str = arg.hamiltonian.ops{j};
        c = arg.hamiltonian.coeffs(j);
        psi_p = apply_pauli_string_to_state(pauli_str, psi);
        energy = energy + c * real(psi' * psi_p);
    end
    energy = energy + arg.hamiltonian.offset;
end

function circuit = Twolocalsim(circuitinfo, parameters)
    Gates = [];
    for i = 1:circuitinfo.reps
        gates_rot = [];
        for j = 1:length(circuitinfo.rotation_blocks)
            gate_str = circuitinfo.rotation_blocks(j) + 'Gate';
            Gates_block = str2func(gate_str);
            gates_rot = [gates_rot, Gates_block([1:circuitinfo.number_qubits], parameters((i-1)*circuitinfo.number_qubits+1:i*circuitinfo.number_qubits))'];
        end
        if circuitinfo.entanglement == "linear"
            gates = [
                cxGate(1:circuitinfo.number_qubits-1, 2:circuitinfo.number_qubits)
            ];
        elseif circuitinfo.entanglement == "pairwise"
            gates = [
                cxGate(1:2:circuitinfo.number_qubits-1, 2:2:circuitinfo.number_qubits)
                cxGate(2:2:circuitinfo.number_qubits-1, 3:2:circuitinfo.number_qubits);
            ];
        else
            gates = [];
        end
        Gates = [Gates, gates_rot, gates'];
    end

    final_rot = [];
    for j = 1:length(circuitinfo.rotation_blocks)
        gate_str = circuitinfo.rotation_blocks(j) + 'Gate';
        Gates_block = str2func(gate_str);
        final_rot = [final_rot, Gates_block([1:circuitinfo.number_qubits], parameters((i-1)*circuitinfo.number_qubits+1:i*circuitinfo.number_qubits))'];
    end

    Gates  = [Gates, final_rot];
    circuit = quantumCircuit(Gates);
end

function Ary = strconvert2(bitstring_data, vqeqc)
    sz = size(bitstring_data);
    num_rows = sz(1);

    Ary = cell(num_rows,1);

    for r = 1:num_rows
        if num_rows == 1
            str = char(bitstring_data);
        else
            str = char(bitstring_data(r,:));
        end

        nums = str - '0';
        Ary{r} = nums;
        len = length(nums);
        l = sqrt(len);
        if mod(l,1) == 0
            nums2d = reshape(nums, l, l)';
        else
            nums2d = nums;
        end

        figure
        b = bar3(nums2d);
        colormap(vqeqc)
        grid off
        axis tight
        for k = 1:length(b)
            b(k).CData = b(k).ZData;
            b(k).FaceColor = 'interp';
        end
        grid off

        set(gca,'XTick',[], 'YTick', [])
    end

    labels = { ...
    '|{-1}, {-1}⟩', '|{-1}, {1}⟩', ...
    '|{-1}, {1}⟩', '|{1}, {1}⟩', ...
    '|{1}, {-1}⟩', '|{1}, {1}⟩', ...
    '|{-1}, {-1}⟩', '|{-1}, {1}⟩'};

    set(gca, 'XTickLabel', labels, 'XTick', 1:4);
    set(gca, 'YTickLabel', labels, 'YTick', 1:4);
    xtickangle(45)
    set(gca, 'FontSize', 48)

    zmin = 0;
    zmax = round(max(abs(nums2d(:))),1);
    zticks([zmin zmax])
    zticklabels({'0', sprintf('%.2f', 1)})
    set(gca, 'FontSize', 20)
end


function stop = log_output(xPassed, optimValues, state)
    global cost_log iterLogger cost_func_global
    stop = false;
    if ~( (ischar(state) && strcmpi(state,'iter')) || (isstring(state) && state=="iter") )
        return;
    end

    try
        xVec = [];
        if isnumeric(xPassed) && isvector(xPassed)
            xVec = xPassed(:)';
        elseif isstruct(xPassed)
            fn = fieldnames(xPassed);
            for k = 1:numel(fn)
                v = xPassed.(fn{k});
                if isnumeric(v) && isvector(v)
                    xVec = v(:)'; break;
                end
            end
        end

        if isempty(xVec) && isstruct(optimValues) && isfield(optimValues,'x')
            v = optimValues.x;
            if isnumeric(v) && isvector(v)
                xVec = v(:)';
            end
        end

        if isempty(xVec)
            return;
        end

        fval = [];
        if isstruct(optimValues)
            tryFields = {'bestfval','bestf','fval','fbest','currentfval','currentf','objective','min','f'};
            for c = 1:numel(tryFields)
                if isfield(optimValues, tryFields{c})
                    cand = optimValues.(tryFields{c});
                    if isnumeric(cand) && isscalar(cand)
                        fval = cand; break;
                    end
                end
            end
            if isempty(fval)
                fn2 = fieldnames(optimValues);
                for k = 1:numel(fn2)
                    cand = optimValues.(fn2{k});
                    if isnumeric(cand) && isscalar(cand)
                        fval = cand; break;
                    end
                end
            end
        elseif isnumeric(optimValues) && isscalar(optimValues)
            fval = optimValues;
        end

        if isempty(fval) && ~isempty(cost_func_global)
            try
                fval = cost_func_global(xVec(:));
            catch
                warning('log_output:evalFail - could not evaluate objective fallback.');
                return;
            end
        end

        if isempty(fval)
            return;
        end

        iterLogger = iterLogger + 1;
        newRow = [iterLogger, xVec, fval];
        cost_log = [cost_log; newRow];

    catch ME
        warning('log_output:failedToLog - %s', ME);
        return;
    end
end

