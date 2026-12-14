# Vicsek + PySR v2 (raw neighbour angles only)

pip install pysr numpy pandas scikit-learn matplotlib

python vicsek_sim.py          ## sanity check -> sim_check.png  
python generate_data.py       ## train_data.csv, val_data.csv  
python fit_pysr.py            ## real PySR (first run installs Julia; needs internet) -> pysr_model.pkl, equation.txt  
python validate.py            ## RMSE / R2 / scatter  
python physics_validation.py  ## swap equation into simulator, 5-seed polarization comparison  
python print_equation.py      ## print discovered equation + Pareto front  
