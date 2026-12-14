# Vicsek + PySR v2 (raw neighbour angles only)

pip install pysr numpy pandas scikit-learn matplotlib

python vicsek_sim.py          # sanity check -> sim_check.png
python generate_data.py       # train_data.csv, val_data.csv
python fit_pysr.py            # real PySR (first run installs Julia; needs internet) -> pysr_model.pkl, equation.txt
python validate.py            # RMSE / R2 / scatter
python physics_validation.py  # swap equation into simulator, 5-seed polarization comparison
python print_equation.py      # print discovered equation + Pareto front

What changed vs v1:
- PySR inputs are d1..d5 (heading of the 5 nearest neighbours minus own heading) and n_neighbors.
  No mean heading and no angle_diff, so PySR must discover the averaging itself.
- No silent fallback: if PySR fails, the script errors out instead of faking a result.
- Only rows with n_neighbors <= K are used, so the equation sees every neighbour.
- Paths are relative; physics check uses 5 seeds and the last-50-step average.
- Validation prints the theoretical noise-floor RMSE (eta/sqrt(12)) next to your RMSE.
