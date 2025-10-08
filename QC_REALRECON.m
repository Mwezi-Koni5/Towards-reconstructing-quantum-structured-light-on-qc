%% This requires IBM's qiskit runtime packages
clc;
clear;
close all;

%%

channel=""

apiToken=""


service = QiskitRuntimeService(channel,apiToken,[]);
%%

%%Define backend and access

service.Start_session=true;

service.hub=""
service.group=""
service.project=""

%%
service.program_id = "estimator";
service.Start_session = true;

backend=""; 

%% Enable the session and Estimator
session = Session(service, backend);  
estimator = Estimator(session=session);
%%
% Setup for Two-Qubit Quantum State Tomography Using VQE



twophoton = "T";
dim=2;
numParticles = 2;

numMeasurements = 4*nchoosek(dim, 2)+dim;

T = ProduceProjectionsmat(dim, twophoton);
T=double(T);
TestState = reshape(eye(dim), [dim^numParticles, 1]);

Testrho = kron(TestState, TestState');

rhoflat = reshape(Testrho, [(dim^numParticles)^2, 1]); 
%% compute 

Measurements = (T*rhoflat);
M=Measurements;
[MeasurementsFor_Disp, DensityMat_For_Disp] = MatricesForplots(Measurements, rhoflat, dim,numMeasurements);


%visualises the measurements
MeasurementsFor_Disp = reshape(Measurements, [numMeasurements, numMeasurements])
imagesc(MeasurementsFor_Disp)


%% 1. Mapping the problem (Maxcut problem) to qubits/Quantum Hamiltonian 

Linear    = -(T'* M + (M' * T)');
Quadratic = T'* T;
constant  = M'* M;


Qubo = QuadraticProgram(Linear,Quadratic,constant);
 [Pauli_terms,Pauli_Coeff, Offset_value] = Qubo.To_ising(Linear,Quadratic,constant);
hamiltonian.Pauli_Term = Pauli_terms;
 hamiltonian.Coeffs = Pauli_Coeff;

%% 2. Choosing the ansatz circuit/s
circuit.reps=3;
circuit.entanglement = "pairwise";
circuit.number_qubits = strlength(Pauli_terms(1));
circuit.num_parameters = (circuit.reps+1)*circuit.number_qubits;
circuit.rotation_blocks="ry";

%% Arguments for the optimizer 
arg.hamiltonian = hamiltonian;
arg.circuit     = circuit;
arg.estimator   = estimator;

%% Define the cost function
cost_func = @(theta) cost_function(theta,arg);

%% Set the parameters for MATLAB surrogateopt global optimizer 

x0 = 0.1*ones(circuit.num_parameters,1);
max_iter = 800;

lower_bound = repmat(-2*pi,circuit.num_parameters,1);
upper_bound = repmat( 2*pi,circuit.num_parameters,1);

options = optimoptions("surrogateopt",...
    "MaxFunctionEvaluations",max_iter, ...
    "PlotFcn","optimplotfval",...
    "InitialPoints",x0);

%% 3. Executing the quantum VQE algorithm using the qiskit Estimator primititve and MATLAB 

rng default 

[angles,minEnergy] = surrogateopt(cost_func,lower_bound,upper_bound,options);

%% 4. Find the solution which is the bitstring with the highest probability


ansatz = Twolocal(circuit, angles);

sampler = Sampler (session=session);

job = sampler.run(ansatz,sampler.options.service);
results = sampler.Results(job.id);
string_data = string(fieldnames(results.quasi_dists));
bitstring_data = replace(string_data,"x","");
probabilities = cell2mat(struct2cell(results.quasi_dists));

bitstring_maxprobability = string_data(find(probabilities==max(probabilities)));
fprintf('The quantum solution is: [ %s ]\n', bitstring_maxprobability);


%%

bitstrings = fieldnames(results.quasi_dists);
counts = struct2array(results.quasi_dists);


bar(counts)
title('Bitstring Distribution')
xlabel('Bitstrings')
ylabel('Counts')

set(gca, 'XTick', 1:length(bitstrings), 'XTickLabel', bitstrings)
xtickangle(45) 

%% Define the cost function to calculate the expectation value of the derived Hamiltonian
function [energy] = cost_function(parameters,arg)    

    % Construct the variational circuit 
    ansatz = Twolocal(arg.circuit, parameters);

    estimator = arg.estimator;
    job       = estimator.run(ansatz,arg.hamiltonian);

    %%%% Retrieve the results back
    results   = estimator.Results(job.id);
    energy    = results.values;
end
function [Ary]=strconvert(bitstring_data)
sz=size(bitstring_data)
if sz(1)==1
sol=convertStringsToChars(bitstring_data)
Ary=zeros(length(sol)-1,1);
for k=1:length(Ary)
    Ary(k)=str2num(sol(k+1));
end
l=sqrt(length(sol)-1);

imagesc(Ary)
else
    for r=1:sz(1)
        Res=bitstring_data(r,:);
        sol=convertStringsToChars(Res)
        Ary=zeros(length(sol)-1,1);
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
Basis = eye( dim ); 

c=1;
for k = 1:dim 
State = Basis(:, k);
Projjsinglephoton{c} = kron(State, conj(transpose(State)));
c=c+1;
end

for k = 1:dim 
    j = k+1;
   while j<=dim
       for al =  [1, -1, 1i, -1i]
           State =vpa((Basis(:, k) + al*Basis(:, j)) ./ (sqrt(2)));
           Projjsinglephoton{c} =vpa(kron(State, State'));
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

function [MeasurementsFor_Disp, DensityMat_For_Disp] = MatricesForplots(Measurements, rhoflat, dim,numMeasurements)

MeasurementsFor_Disp = reshape(Measurements, [numMeasurements, numMeasurements]);

DensityMat_For_Disp = reshape(rhoflat, [dim^2, dim^2]);
imagesc(DensityMat_For_Disp)
end
