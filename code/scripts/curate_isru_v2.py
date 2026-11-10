"""Curacion v2 del modelo de S. ruber (CarveMe + SMIM).

1. Reacciones restringidas solo al sentido inverso (lb < 0, ub <= 0) se
   reescriben en sentido directo con cotas (0, -lb). El espacio de flujos no
   cambia; elimina el artefacto por el que MEMOTE detecta ciclos generadores
   de energia (MEMOTE reinicia las cotas segun `reversibility` e invierte el
   sentido de estas reacciones).
2. Tres reacciones de captacion de sideroforos-Fe con un proton de
   desbalance (CMCBTFL, CMCBTFabcpp, SALCHS4FEabcpp) se balancean con un H+
   citosolico. Con eso la matriz estequiometrica queda consistente.

Uso: python3 curate_isru_v2.py ENTRADA.xml SALIDA.xml
"""
import sys
import cobra

m = cobra.io.read_sbml_model(sys.argv[1])
mu0 = m.slim_optimize()

rev = []
for r in m.reactions:
    if not r.boundary and r.lower_bound < 0 and r.upper_bound <= 0:
        lb, ub = r.lower_bound, r.upper_bound
        r.add_metabolites({met: -2 * c for met, c in r.metabolites.items()})
        r.bounds = (-ub, -lb)
        rev.append(r.id)

bal = []
for rid in ("CMCBTFL", "CMCBTFabcpp", "SALCHS4FEabcpp"):
    r = m.reactions.get_by_id(rid)
    dH = r.check_mass_balance().get("H", 0)
    if dH:
        r.add_metabolites({m.metabolites.h_c: -dH})
        r.notes["curation_v2"] = "Proton balanced (%+g h_c)" % -dH
        bal.append(rid)

m.id = m.id + "_v2"
cobra.io.write_sbml_model(m, sys.argv[2])
print("reescritas en sentido directo (%d): %s" % (len(rev), ", ".join(rev)))
print("balanceadas en H (%d): %s" % (len(bal), ", ".join(bal)))
print("crecimiento con el medio por defecto: %.4f -> %.4f" % (mu0, m.slim_optimize()))
