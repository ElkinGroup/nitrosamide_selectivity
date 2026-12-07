"""
This script runs inside one cluster job, and is NOT called by hand.

Each molecule's run.sh calls this script to do the following:
    1. GFN2-xTB OPT+FREQ. Retried from a displaced geometry if structure is not minimised.
    2. r2SCAN-3c OPT+FREQ or SP. Retried from a displaced geometry if structure is not minimised.
    3. Copy the results to final.xyz and job.out, later read by extract_descriptors.py.

The following tags are reported on stdout:
    XTB_IMAG_GOOD   : no imaginary frequencies, attempt accepted
    XTB_IMAG_OK     : worst imaginary frequency within threshold, attempt accepted
    XTB_IMAG_BAD    : worst imaginary frequency outside threshold, accepted with warning if DFT OPT+FREQ is next, rejected if DFT SP is next
    DFT_IMAG_GOOD   : no imaginary frequencies, attempt accepted
    DFT_IMAG_OK     : worst imaginary frequency within threshold, attempt accepted
    DFT_IMAG_BAD    : worst imaginary frequency outside threshold, attempt rejected
    DFT_SP_GOOD     : single point finished normally
"""

import argparse
import re
import shlex
import shutil
import subprocess
from pathlib import Path
import math


RE_XTB_FREQ = re.compile(r"^\s*Frequencies\s*--\s*(.*)$")  # xtb freq (g98) regex
RE_DFT_FREQ = re.compile(r"^\s*(\d+):\s*([-+]?\d+(?:\.\d*)?)\s+cm\*\*-1")  # dft freq regex


def run(command, cwd, output):
    """Run command and write stdout and stderr to one output file."""
    command_list = shlex.split(command)
    with output.open("w", encoding="utf-8") as file:
        run_command = subprocess.run(command_list, cwd=cwd, stdout=file, stderr=file)
    if run_command.returncode != 0:
        raise SystemExit(f"Failed to run: {command}")


def read_xtb_freq(path):
    """Find the list of frequencies from xTB opt+freq (g98)"""
    freqs = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        match = RE_XTB_FREQ.match(line)
        if match:
            freq_values = match.group(1).split()
            for freq in freq_values:
                freqs.append(float(freq))
    return freqs


def run_xtb(root, xtb, charge, n_atoms, mode, max_tries, cutoff):
    """Run the xTB opt+freq"""
    current = root / "init.xyz"  # initial geometry
    accepted = None
    attempt_best = None
    freq_worst_best = None

    for attempt in range(1, max_tries + 1):
        print(f"=== xTB attempt {attempt} ===")
        attdir = root / f"xtb_att{attempt}"
        if attdir.exists():
            shutil.rmtree(attdir)
        attdir.mkdir()
        shutil.copyfile(current, attdir / "geom.xyz")

        command = f"{xtb} geom.xyz --gfn 2 --chrg {charge} --uhf 0 --ohess verytight --alpb ch2cl2"
        run(command, attdir, attdir / "opt_freq.out")

        g98 = attdir / "g98.out"
        geom_new = attdir / "xtbhess.xyz"

        freqs = read_xtb_freq(g98)

        # makes sure that there is the expected number of vibrational modes (3N-6 for nonlinear molecules)
        if len(freqs) != 3 * n_atoms - 6:
            raise SystemExit(f"found {len(freqs)} xTB frequencies, expected {3 * n_atoms - 6}")

        # check if there are imaginary vibrational modes, and if so, retry the opt+freq with new geometry
        n_imag = 0
        for freq in freqs:
            if freq < 0:
                n_imag += 1
        freq_worst = min(freqs)
        if n_imag == 0:
            accepted = attempt
            print("XTB_IMAG_GOOD")
            break
        if freq_worst_best is None or freq_worst_best < freq_worst:
            attempt_best = attempt
            freq_worst_best = freq_worst
        if attempt < max_tries and geom_new.is_file():
            current = geom_new  # retry with new geometry
            continue
        break

    # after three attempts, if imaginary frequencies remain, check if they are within the tolerated threshold
    if accepted is None:
        if freq_worst_best >= cutoff:
            accepted = attempt_best
            print(f"XTB_IMAG_OK -- worst imaginary frequency: {freq_worst_best:.2f} cm-1 within acceptable threshold: {cutoff:.2f} cm-1")
        else:
            print(f"XTB_IMAG_BAD -- worst imaginary frequency: {freq_worst_best:.2f} cm-1  not within acceptable threshold: {cutoff:.2f} cm-1")
            if mode == "sp":
                raise SystemExit(f"xTB failed to reach an acceptable minimum after {max_tries} attempt(s)")
            accepted = attempt_best
            print(f"WARNING: xTB geometry passed to DFT optimization despite failing to reach an acceptable minimum after {max_tries} attempt(s)")
    
    accepted_dir = root / f"xtb_att{accepted}"
    shutil.copyfile(accepted_dir / "xtbopt.xyz", root / "xtbopt.xyz")
    shutil.copyfile(accepted_dir / "opt_freq.out", root / "xtb.out")
    return root / "xtbopt.xyz"


def read_dft_freq(text, n_atoms):
    """Find the list of frequencies from DFT opt+freq"""
    n_modes = 3 * n_atoms
    head = text.find("VIBRATIONAL FREQUENCIES")
    if head < 0:
        raise SystemExit("no VIBRATIONAL FREQUENCIES section")
    freqs = []
    lines = text[head:].splitlines()
    for line in lines:
        match = RE_DFT_FREQ.match(line)
        if match:
            freq = float(match.group(2))
            freqs.append(freq)
            if len(freqs) == n_modes:  # stop after expected number of vibrational modes
                break
    if len(freqs) != n_modes:
        raise SystemExit(f"found {len(freqs)} frequencies, expected {n_modes}")
    return freqs


def write_displaced_geometry(trajectory, amplitude, output):
    """Displace the DFT geometry along the imaginary frequency mode to retry opt+freq."""
    lines = trajectory.read_text(encoding="utf-8").splitlines()  # reads the pltvib animation frames
    frames = []
    line_number = 0

    while line_number < len(lines):
        if not lines[line_number].strip():  # check if line is blank
            line_number += 1
            continue

        n_atoms = int(lines[line_number].split()[0])
        start = line_number + 2
        stop = start + n_atoms
        rows = lines[start:stop]

        frame = []

        for row in rows:
            fields = row.split()
            element = fields[0]
            x = float(fields[1])
            y = float(fields[2])
            z = float(fields[3])
            frame.append((element, x, y, z))

        frames.append(frame)
        line_number += n_atoms + 2

    reference = frames[0]
    frame_max = None
    disp_max_max = 0

    for frame in frames[1:len(frames) // 2]:  # identify the frame with the largest atomic displacement
        disp_max = 0

        for atom, ref in zip(frame, reference):  # identify the atom with the largest displacement per frame
            dx = atom[1] - ref[1]
            dy = atom[2] - ref[2]
            dz = atom[3] - ref[3]
            disp = math.sqrt(dx**2 + dy**2 + dz**2)

            if disp > disp_max:
                disp_max = disp

        if disp_max > disp_max_max:
            frame_max = frame
            disp_max_max = disp_max

    if disp_max_max == 0:
        raise SystemExit("largest displacement is zero")
    scale = amplitude / disp_max_max  # scale displacement to desired amplitude

    with output.open("w", encoding="utf-8", newline="\n") as file:
        print(len(reference), file=file)
        print(f"max atomic displacement: {amplitude:.3f} A", file=file)

        for atom, moved in zip(reference, frame_max):
            element = atom[0]
            x = atom[1] + scale * (moved[1] - atom[1])
            y = atom[2] + scale * (moved[2] - atom[2])
            z = atom[3] + scale * (moved[3] - atom[3])
            print(f"{element:<2s} {x:16.10f} {y:16.10f} {z:16.10f}", file=file)


def run_dft(root, orca, orcadir, mode, n_atoms, cutoff, max_tries, amplitude, start_geometry):
    """Run the DFT job in ORCA"""
    shutil.copyfile(start_geometry, root / "cur.xyz")

    if mode == "sp":
        attdir = root / "att1"

        if attdir.exists():
            shutil.rmtree(attdir)
        attdir.mkdir()

        shutil.copyfile(root / "cur.xyz", attdir / "geom.xyz")
        shutil.copyfile(root / "job.inp", attdir / "job.inp")

        command = f"{orca} job.inp"
        run(command, attdir, attdir / "job.out")

        text = (attdir / "job.out").read_text(encoding="utf-8")
        if "ORCA TERMINATED NORMALLY" not in text:
            raise SystemExit("ORCA single point did not terminate normally")

        print("DFT_SP_GOOD")
        return attdir

    accepted = None
    attempt_best = None
    freq_worst_best = None

    for attempt in range(1, max_tries + 1):
        print(f"=== ORCA attempt {attempt} ===")

        attdir = root / f"att{attempt}"
        if attdir.exists():
            shutil.rmtree(attdir)
        attdir.mkdir()

        shutil.copyfile(root / "cur.xyz", attdir / "geom.xyz")
        shutil.copyfile(root / "job.inp", attdir / "job.inp")

        command = f"{orca} job.inp"
        run(command, attdir, attdir / "job.out")

        text = (attdir / "job.out").read_text(encoding="utf-8")
        freqs = read_dft_freq(text, n_atoms)

        mode_worst = None
        freq_worst = None

        # makes sure that there is the expected number of vibrational modes (3N-6 for nonlinear molecules)
        for mode_i in range(6, len(freqs)):  # skips the 6 translational/rotational modes
            freq = freqs[mode_i]

            if freq < 0:
                if freq_worst is None or freq < freq_worst:
                    mode_worst = mode_i
                    freq_worst = freq
        # check if there are imaginary vibrational modes, and if so, retry the opt+freq with new geometry
        if freq_worst is None:
            accepted = attempt
            print("DFT_IMAG_GOOD")
            break
        if freq_worst_best is None or freq_worst > freq_worst_best:
            attempt_best = attempt
            freq_worst_best = freq_worst
        if attempt == max_tries:
            break
        pltvib = Path(orcadir) / "orca_pltvib"  # generate animation frames of worst imaginary mode
        command = f"{pltvib} job.hess {mode_worst}"
        run(command, attdir, attdir / "pltvib.log")
        trajectory = attdir / f"job.hess.v{mode_worst:03d}.xyz"
        write_displaced_geometry(trajectory, amplitude, root / "cur.xyz")
    # after three attempts, if imaginary frequencies remain, check if they are within the tolerated threshold
    if accepted is None:
        if freq_worst_best is None:
            raise SystemExit("ORCA produced no acceptable frequency result")

        if freq_worst_best >= cutoff:
            accepted = attempt_best
            print(f"DFT_IMAG_OK -- worst imaginary frequency: {freq_worst_best:.2f} cm-1 within acceptable threshold: {cutoff:.2f} cm-1")
        else:
            print(f"DFT_IMAG_BAD -- worst imaginary frequency: {freq_worst_best:.2f} cm-1 not within acceptable threshold: {cutoff:.2f} cm-1")
            raise SystemExit(f"DFT failed to reach an acceptable minimum after {max_tries} attempt(s)")

    return root / f"att{accepted}"


def main():
    """Run the xTB step, then the DFT step, then save the results"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--xtb", required=True)
    parser.add_argument("--orca", required=True)
    parser.add_argument("--orcadir", required=True)
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--atoms", type=int, required=True)
    parser.add_argument("--mode", choices=("opt", "sp"), required=True)
    parser.add_argument("--xtb-tries", type=int, required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--dft-tries", type=int, required=True)
    parser.add_argument("--ampl", type=float, required=True)
    args = parser.parse_args()

    root = Path.cwd()

    xtb_geometry = run_xtb(root, args.xtb, args.charge, args.atoms, args.mode, args.xtb_tries, args.cutoff)
    accepted_dir = run_dft(root, args.orca, args.orcadir, args.mode, args.atoms, args.cutoff, args.dft_tries, args.ampl, xtb_geometry)

    shutil.copyfile(accepted_dir / "job.out", root / "job.out")

    property_file = accepted_dir / "job.property.txt"
    if property_file.is_file():
        shutil.copyfile(property_file, root / "job.property.txt")

    if args.mode == "opt":
        shutil.copyfile(accepted_dir / "job.xyz", root / "job.xyz")
        shutil.copyfile(accepted_dir / "job.hess", root / "job.hess")
        shutil.copyfile(accepted_dir / "job.xyz", root / "final.xyz")
    else:
        shutil.copyfile(xtb_geometry, root / "final.xyz")

    print(f"accepted {accepted_dir.name}")


if __name__ == "__main__":
    main()