#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 20 22:27:04 2026

@author: fabian
"""
from PyFEM import nodes, framesystems, elements
import numpy as np
from Library.solids import Solid
from Library.shapes2D import Shape2D


class SlotStone(object):
    def __init__(
        self, 
        width: float|int,
        length: float|int,
        height: float|int,
        form: str,
        material: Solid
    ):
        self.width = width
        self.length = length
        self.height = height
        self.form = form.upper()
        self.material = material
        pass
    

class Shaft(object):
    def __init__(
        self,
        setOfNodes: list[nodes.Node],
        setOfShapes: list[Shape2D],
        material: Solid,
        K_A: float|int = 1.5,
        torque: float|int = 0,
    ):
        """
        Shaft-Object used for stress-strain analysis

        Args:
            setOfNodes (list, optional): list of nodes of the shaft (bearings and such)
            material (Solid, optional): Material of the Shaft. Defaults to None.
            K_A (float, optional): Application factor. Defaults to 1.5.
            torque (float, optional): Torque acting on the shaft [Nmm]. Defaults to 0.
        """
        self.K_A = K_A
        self.setOfNodes = setOfNodes
        self.setOfShapes = setOfShapes
        self.torque = torque
        self.material = material
        first = self.setOfNodes[0]
        last =  self.setOfNodes[-1]
        x = last.x - first.x
        y = last.y - first.y
        self.length = (x**2 + y**2)**0.5
        
    def calculate_bending(
        self
    ):
        """
        Calculate Q(x), M(x), w(x) and W(x) where: \n
        Q(x) is the load acting on the shaft at position x \n
        M(x) is the bending moment at position x \n
        w(x) is the tilt of the axis at position x \n
        W(x) is the displacement of the axis at position x \n

        :returns:
            Mbmax, system, ('displacements', 'reactions', 'element_forces', 'extremes_per_element', 'extremes', 'equilibrium', 'u_max', 'auto_fixed')
        """
        els = []
        self.setOfNodes[-1].force *= self.K_A
        for i, b in enumerate(self.setOfNodes[:-1]):
            b.force *= self.K_A
            s = self.setOfShapes[i]
            els.append(
                elements.Element(
                    start=b, end=self.setOfNodes[i+1], subscript=i+1,
                    E=self.material.young, A=s.A, I=s.Iy,
                    hinge_start=False, hinge_end=False
                )
            )
        smid = framesystems.FrameSystem(elements=els, nodes=self.setOfNodes)
        obj, results = smid.solve()
        self.Mbmax = max(
            abs(results["extremes"]["M_max"]["value"]),
            abs(results["extremes"]["M_min"]["value"])
        )

        self.Mbmax_position = (
            results["extremes"]["M_max"]["x"]
            if abs(results["extremes"]["M_max"]["value"])
               >= abs(results["extremes"]["M_min"]["value"])
            else results["extremes"]["M_min"]["x"]
        )
        return self.Mbmax, smid, smid.results()


    def set_diameter(
            self, bending: bool,
            bigBearingDistance: bool):
        """
        Berechnung des Nenndurchmessers der Welle \n
        gemäß dem Flussdiagramm aus RM 11.21

        Argumente:
            bending (bool): Ist das Biegemoment bekannt?
            bigBearingDistance (bool): Sind die Lager weit voneinander entfernt?
        """
        p = self.material.sigma_Bw / (1.73 * self.material.tau_Ds)
        if not self.torque:
            d = 3.4 * (self.Mbmax / self.material.sigma_Bw) ** (1 / 3)
        else:
            if bending:
                try:
                    self.Mv = np.sqrt((self.Mbmax * self.K_A) ** 2 + 0.75 * (p * self.torque * self.K_A) ** 2)
                except Exception as e:
                    if bigBearingDistance:
                        self.Mv = 2.1 * self.torque * self.K_A
                    else:
                        self.Mv = 1.17 * self.torque * self.K_A
                d = 3.4 * (self.Mv / self.material.sigma_Bw) ** (1 / 3)
            else:
                d = 2.7 * (self.torque * self.K_A / self.material.tau_Ds) ** (1 / 3)
        self.designDiameter = d
        return d


    def calculate_polygon_connection(self, form, d1, d2, e1, c):
        """
        Berechnung der Spannung auf der Polygonwelle und der Mindestwandstärke des Außenbereichs

        Argumente:
            form (str): P3G oder P4C
            d1 (float): geometrischer Parameter laut RM/TB 12-5 [mm]
            d2 (float): geometrischer Parameter laut RM/TB 12-5 [mm]
            e1 (float): geometrischer Parameter laut RM/TB 12-5 [mm]
            c (float): Profilfaktor \n
                für P3G \n
                wenn d4 <= 35 mm: c = 1,44 \n
                sonst wenn d > 35 mm: c = 1,2 \n
                \n
                für P4C \n
                c = 0,7

        Rückgabe:
            tuple: Druck
        """
        match form.upper():
            case "P3G":
                pressure = self.torque * self.K_A / (self.length * (0.75 * np.pi * e1 + 0.05 * d1 ** 2))
            case "P4C":
                er = (d1 - d2) / 4
                dr = d2 + 2 * er
                pressure = self.torque * self.K_A / (self.length * (np.pi * er * dr + 0.05 * dr ** 2))
            case _:
                raise ValueError(f"wrong form: {form}. must be 'P3G' or 'P4C'")
        s_min = c * (self.torque * self.K_A / (1.5 * self.length * self.material.Re)) ** (1 / 2)
        return pressure, s_min
    
    def calc_slotstone_connection(
        self,
        stone: SlotStone,
        slotDept: float,
        numOfStones: int
        ):
        "TODO: see RM and RM/TB"
        roundtype = ["A", "E", "C"]
        eqTorque = self.torque * self.K_A
        self.stone = stone
        phi = 1 if numOfStones else 2
        htr = self.stone.height - slotDept
        ltr = self.stone.length - self.stone.width if self.stone.form in roundtype else self.stone.length
        q = 2 * eqTorque / (self.diameter * phi * numOfStones * htr * ltr)
        text = (
            r"  "
            )

    def set_hollow_shaft_diameter(
            self, innerDiameter: float, bending: bool,
            bigBearingDistance: bool
    ):
        """
        Berechnung des Nenndurchmessers der Welle \n
        gemäß dem Flussdiagramm aus RM 11.21

        Argumente:
            bending (bool): Ist das Biegemoment bekannt?
            bigBearingDistance (bool): Sind die Lager weit voneinander entfernt?
        """
        k = innerDiameter / self.diameter
        p = self.material.sigma_Bw / (1.73 * self.material.tau_Ds)
        if not self.torque:
            d = 3.4 * (self.Mbmax / ((1 - k ** 4) * self.material.sigma_Bw)) ** (1 / 3)
            self.Mv = self.Mbmax
        else:
            if bending:
                try:
                    self.Mv = np.sqrt((self.Mbmax) ** 2 + 0.75 * (p * self.torque * self.K_A) ** 2)
                except Exception as e:
                    if bigBearingDistance:
                        self.Mv = 2.1 * self.torque * self.K_A
                    else:
                        self.Mv = 1.17 * self.torque * self.K_A
                d = 3.4 * (self.Mv / ((1 - k ** 4) * self.material.sigma_Bw)) ** (1 / 3)
            else:
                d = 2.7 * (self.torque * self.K_A / ((1 - k ** 4) * self.material.tau_Ds)) ** (1 / 3)
                self.Mv = self.torque * self.K_A
        self.designDiameter = d
        return d


    def markdown(self) -> str:
        """Create a Markdown report of the shaft design calculation."""

        lines = [
            "# Wellenauslegung",
            "",
            "## 1. Werkstoffkennwerte",
            "",
            f"- Biegewechselfestigkeit: "
            f"$\\sigma_{{BW}} = {self.material.sigma_Bw:.3f}\\,\\mathrm{{N/mm^2}}$",
            f"- Torsionsdauerfestigkeit: "
            f"$\\tau_{{DS}} = {self.material.tau_Ds:.3f}\\,\\mathrm{{N/mm^2}}$",
            f"- Streckgrenze: "
            f"$R_e = {self.material.Re:.3f}\\,\\mathrm{{N/mm^2}}$",
            f"- Anwendungsfaktor: $K_A = {self.K_A}$",
            ""
        ]
        lines.extend([
            "## 2. Belastung",
            "",
            f"- Maximales Biegemoment: "
            f"$M_{{b,\\max}} = {self.Mbmax:.3f}\\,\\mathrm{{Nmm}}$",
            f"- Position des maximalen Biegemoments: "
            f"$x = {self.Mbmax_position:.3f}\\,\\mathrm{{mm}}$",
            f"- Drehmoment: $T = {self.torque:.3f}\\,\\mathrm{{Nmm}}$",
            "",
            "Der Anwendungsfaktor ist bereits in den Knotenkräften "
            "berücksichtigt und wird auf das Biegemoment nicht erneut "
            "angewendet.",
            "",
        ])

        p = self.material.sigma_Bw / (1.73 * self.material.tau_Ds)

        lines.extend([
            "Das Verhältnis der Werkstoffkennwerte beträgt:",
            "",
            f"$$p = \\frac{{\\sigma_{{BW}}}}{{1.73\\,\\tau_{{DS}}}}"
            f" = {p:.5f}$$",
            "",
        ])

        if not hasattr(self, "designDiameter"):
            lines.extend([
                "**Keine Berechnung vorhanden.** "
                "Bitte zuerst die Durchmesserberechnung ausführen.",
                "",
            ])
        else:
            d = self.designDiameter

            if self.torque == 0:
                lines.extend([
                    "Es liegt kein Drehmoment an. Der Durchmesser "
                    "wird anhand der Biegebeanspruchung bestimmt:",
                    "",
                    "$$d = 3.4\\sqrt[3]{"
                    "\\frac{M_{b,\\max}}{\\sigma_{BW}}}$$",
                    "",
                    f"$$d = 3.4\\sqrt[3]{{"
                    f"\\frac{{{self.Mbmax:.3f}}}"
                    f"{{{self.material.sigma_Bw:.3f}}}}}"
                    f" = {d:.3f}\\,\\mathrm{{mm}}$$",
                    "",
                ])
            elif hasattr(self, "Mv"):
                lines.extend([
                    "Das verwendete Vergleichsmoment beträgt:",
                    "",
                    f"$$M_v = {self.Mv:.3f}\\,\\mathrm{{Nmm}}$$",
                    "",
                    "Der berechnete Entwurfsdurchmesser beträgt:",
                    "",
                    f"$$d = {d:.3f}\\,\\mathrm{{mm}}$$",
                    "",
                ])
            else:
                lines.extend([
                    f"Der berechnete Entwurfsdurchmesser beträgt "
                    f"$d = {d:.3f}\\,\\mathrm{{mm}}$.",
                    "",
                ])

        lines.extend([
            "## 4. Ergebnis und Festigkeitsnachweis",
            "",
        ])

        if hasattr(self, "designDiameter"):
            lines.extend([
                f"Der berechnete Entwurfsdurchmesser beträgt "
                f"**$d = {self.designDiameter:.3f}\\,\\mathrm{{mm}}$**.",
                "",
                "Der Entwurfsdurchmesser ist eine Vorbemessung. "
                "Der abschließende Festigkeitsnachweis einschließlich "
                "Biege- und Torsionsspannungen, Kerbeinfluss sowie "
                "statischer und dynamischer Sicherheit ist separat "
                "durchzuführen.",
                "",
            ])

        return "\n".join(lines)
