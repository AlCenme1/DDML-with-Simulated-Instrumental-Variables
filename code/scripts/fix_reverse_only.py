"""Reescribe en sentido directo las reacciones restringidas solo al sentido
inverso (lb < 0, ub <= 0), sin cambiar el espacio de flujos del modelo.

MEMOTE reinicia las cotas segun la propiedad `reversibility` y trata una
reaccion con cotas (-1000, 0) como irreversible hacia adelante, (0, 1): eso
invierte su sentido y crea ciclos generadores de energia que el modelo
original no tiene. Escribir la reaccion al reves con cotas (0, 1000) es
equivalente para FBA y evita el artefacto.

Uso: python3 fix_reverse_only.py MODELO.xml MODELO_salida.xml
"""
import sys
import cobra

m = cobra.io.read_sbml_model(sys.argv[1])
fixed = []
for r in m.reactions:
    if not r.boundary and r.lower_bound < 0 and r.upper_bound <= 0:
        lb, ub = r.lower_bound, r.upper_bound
        r.add_metabolites({met: -2 * c for met, c in r.metabolites.items()})
        r.bounds = (-ub, -lb)
        fixed.append(r.id)
print("reacciones reescritas (%d):" % len(fixed), ", ".join(fixed))
cobra.io.write_sbml_model(m, sys.argv[2])
