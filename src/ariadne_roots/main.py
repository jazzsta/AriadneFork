"""ARIADNE

A GUI for segmenting root images from Arabidopsis seedlings grown on agar plates.

@kfaizi on GitHub

Todo:
if imported file is not a GIF, block next/prev buttons
try:except for dialog errors?
easier selection of nearby points
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import csv
import copy
import gc
import networkx as nx
import numpy as np
import json
import logging
import re
import threading
import time

from pathlib import Path
from queue import Queue, Empty
from collections import deque
from PIL import Image, ImageTk, ImageSequence
from datetime import datetime
from networkx.readwrite import json_graph

from ariadne_roots import quantify, config, scaling, pareto_functions as pf
from ariadne_roots.analyze import analyze, split_analysis_results

UNIT_TO_CM = {
    "m": 100.0,
    "cm": 1.0,
    "mm": 0.1,
    "um": 1e-4,
    "µm": 1e-4,
    "μm": 1e-4,
    "nm": 1e-7,
    "in": 2.54,
    "inch": 2.54,
    "ft": 30.48,
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


class StartupUI:
    """Startup window interface."""

    def __init__(self, base):
        self.base = base
        self.base.geometry("350x200")

        # master frame
        self.frame = tk.Frame(self.base)
        self.frame.pack(side="top", fill="both", expand=True)

        # salutation
        self.title_frame = tk.Frame(self.frame)
        self.title_frame.pack()

        self.title_label = tk.Label(self.frame, text="Welcome to Ariadne!")
        self.title_label.pack(side="top", fill="both", expand=True)

        # buttons
        self.trace_button = tk.Button(self.frame, text="Trace", command=self.to_trace)
        self.analyze_button = tk.Button(
            self.frame, text="Analyze", command=self.to_analyze
        )

        self.trace_button.pack(side="top", fill="both", expand=True)
        self.analyze_button.pack(side="bottom", fill="both", expand=True)

    def to_trace(self):
        """Swap frames to tracing mode."""
        self.frame.destroy()
        TracerUI(self.base)

    def to_analyze(self):
        """Swap frames to analysis mode."""
        self.frame.destroy()
        AnalyzerUI(self.base)


class TracerUI(tk.Frame):
    """Tracing mode interface."""

    def __init__(self, base):
        super().__init__(base)
        self.base = base
        self.base.geometry("1750x1600")
        self.base.title("Ariadne: Trace")

        # The tracer requires the physical scale before any image is loaded.
        self.distance_pixels = None
        self.distance_real = None
        self.length_unit = None
        self.length_scale_factor = 1.0
        if not self.ask_trace_scale():
            self.base.title("Ariadne")
            self.destroy()
            StartupUI(self.base)
            return

        # Initialize scale factor and the flag for first image import
        self.scale_factor = 1
        self.first_image_imported = False  # Flag to check first image import

        # master frame
        self.frame = tk.Frame(self.base)
        self.frame.pack(side="top", fill="both", expand=True)

        # filename titlebar
        self.title_frame = tk.Frame(self.frame)
        self.title_label = tk.Label(self.title_frame, text="Tracing")
        self.title_label.pack()

        # left-hand menu
        self.menu = tk.Frame(self.frame, width=175, bg="skyblue")
        self.menu.pack(side="top", fill="both")

        self.button_import = tk.Button(
            self.menu, text="Import image file", command=self.import_image
        )
        self.button_next = tk.Button(
            self.menu, text="Next day (e)", command=None, state="disabled"
        )
        self.button_prev = tk.Button(
            self.menu, text="Prev day (q)", command=None, state="disabled"
        )
        self.button_override = tk.Button(
            self.menu, text="Override (r)", command=None, state="disabled"
        )
        self.button_insert = tk.Button(
            self.menu, text="Insert (i)", command=None, state="disabled"
        )
        self.button_undo = tk.Button(
            self.menu, text="Undo (Ctrl-z)", command=None, state="disabled"
        )
        self.button_save = tk.Button(
            self.menu, text="Save (g)", command=None, state="disabled"
        )
        self.button_show = tk.Button(
            self.menu, text="Show/hide tree (t)", command=None, state="disabled"
        )
        self.button_change_root = tk.Button(
            self.menu, text="Change Root (c)", command=None, state="disabled"
        )
        self.button_zoom_in = tk.Button(
            self.menu, text="Zoom In (+)", command=None, state="disabled"
        )
        self.button_zoom_out = tk.Button(
            self.menu, text="Zoom Out (-)", command=None, state="disabled"
        )
        self.button_import.pack(fill="x", side="top")
        self.button_prev.pack(fill="x", side="top")
        self.button_next.pack(fill="x", side="top")
        self.button_override.pack(fill="x", side="top")
        self.button_insert.pack(fill="x", side="top")
        self.button_undo.pack(fill="x", side="top")
        self.button_save.pack(fill="x", side="top")
        self.button_show.pack(fill="x", side="top")
        self.button_change_root.pack(fill="x", side="top")
        self.button_zoom_in.pack(fill="x", side="top")
        self.button_zoom_out.pack(fill="x", side="top")

        # image canvas
        self.canvas = tk.Canvas(self.frame, width=600, height=700, bg="gray")
        self.img = None

        # useful flags
        self.prox_override = False  # tracks whether proximity override is on
        self.inserting = False  # tracks whether insertion mode is on
        self.tree_flag = "normal"  # used for hiding/showing tree's edges
        self.colors = 0  # tracks LR color palette index

        # canvas scrollbars
        self.xsb_frame = tk.Frame(self.frame)
        self.ysb_frame = tk.Frame(self.frame)

        self.xsb = tk.Scrollbar(
            self.xsb_frame, orient="horizontal", command=self.canvas.xview
        )
        self.ysb = tk.Scrollbar(
            self.ysb_frame, orient="vertical", command=self.canvas.yview
        )
        self.xsb.pack(fill="x", expand=True)
        self.ysb.pack(fill="y", expand=True)

        self.canvas.configure(
            xscrollcommand=self.xsb.set,
            yscrollcommand=self.ysb.set,
            scrollregion=(0, 0, 12000, 12000),
        )
        self.canvas.curr_coords = (0, 0)  # for statusbar tracking

        # keybinds for canvas mouse panning (linux)
        self.canvas.bind("<Alt-ButtonPress-1>", self.scroll_start)
        self.canvas.bind("<Alt-B1-Motion>", self.scroll_move)

        # keybinds for canvas mouse panning (mac)
        self.canvas.bind("<Control-ButtonPress-1>", self.scroll_start)
        self.canvas.bind("<Control-B1-Motion>", self.scroll_move)

        # bottom statusbar
        self.statusbar_frame = tk.Frame(self.frame)
        self.statusbar = tk.Label(
            self.statusbar_frame, text="Statusbar", bd=1, relief="sunken", anchor="w"
        )
        self.statusbar.pack(fill="both", expand=True)

        # statusbar elements
        self.day_indicator = ""
        self.override_indicator = ""
        self.inserting_indicator = ""

        # keybinds for statusbar updating
        self.canvas.bind("<Motion>", self.motion_track)
        self.canvas.bind("<KeyRelease>", self.motion_track)

        # highlighting/insertion tests
        self.highlight_choice = 0  # tracks highlighted root when cycling
        self.canvas.bind("<Right>", self.cycle_highlights)

        # place widgets using grid
        self.menu.grid(row=1, column=0, rowspan=3, sticky="news")
        self.title_frame.grid(row=0, column=1, columnspan=2, sticky="ew")
        self.canvas.grid(row=1, column=1, sticky="news")
        self.statusbar_frame.grid(row=3, column=1, columnspan=2, sticky="ew")
        self.xsb_frame.grid(row=2, column=1, sticky="ew")
        self.ysb_frame.grid(row=1, column=2, sticky="ns")

        self.frame.grid_rowconfigure(1, weight=1)
        self.frame.grid_columnconfigure(1, weight=1)

    def ask_trace_scale(self):
        """Require the physical scale before tracing starts."""
        scale_win = tk.Toplevel(self.base)
        scale_win.title("Set Scale")
        scale_win.geometry("380x260")
        scale_win.grab_set()
        result = {"ok": False}

        tk.Label(scale_win, text="Distance in pixels:").pack(pady=5)
        pixels_entry = tk.Entry(scale_win)
        pixels_entry.pack(pady=5)

        tk.Label(scale_win, text="Distance in real units:").pack(pady=5)
        real_entry = tk.Entry(scale_win)
        real_entry.pack(pady=5)

        tk.Label(scale_win, text="Unit of length (e.g., mm, cm):").pack(pady=5)
        unit_entry = tk.Entry(scale_win)
        unit_entry.pack(pady=5)

        def submit():
            try:
                pixels = float(pixels_entry.get())
                real = float(real_entry.get())
                unit = unit_entry.get().strip()
                if pixels <= 0 or real <= 0 or not unit:
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    "Invalid scale",
                    "Enter positive distances and a non-empty unit.",
                    parent=scale_win,
                )
                return
            result.update(
                ok=True,
                pixels=pixels,
                real=real,
                unit=unit,
            )
            scale_win.destroy()

        def cancel():
            scale_win.destroy()

        button_frame = tk.Frame(scale_win)
        button_frame.pack(pady=10)
        tk.Button(button_frame, text="OK", width=10, command=submit).pack(
            side=tk.LEFT, padx=5
        )
        tk.Button(button_frame, text="Cancel", width=10, command=cancel).pack(
            side=tk.LEFT, padx=5
        )

        self.base.wait_window(scale_win)
        if not result["ok"]:
            return False
        self.distance_pixels = result["pixels"]
        self.distance_real = result["real"]
        self.length_unit = result["unit"]
        self.length_scale_factor = self.distance_real / self.distance_pixels
        config.length_scale_factor = self.length_scale_factor
        config.length_scale_unit = self.length_unit
        return True

    def ask_zoom_factor(self):
        """Prompt user to select a zoom factor after importing the first image."""

        def on_ok():
            try:
                # Retrieve the scale factor from the statusbar
                zoom = self.scale_factor
                print(
                    f"Zoom factor selected: {zoom}"
                )  # Debug print, remove if unnecessary
                self.zoom_factor = zoom  # Store zoom factor
                zoom_popup.destroy()
            except ValueError:
                print("Invalid input, zoom factor not updated.")

        def on_cancel():
            zoom_popup.destroy()

        zoom_popup = tk.Toplevel(self.base)
        zoom_popup.title("Choose Zoom")
        zoom_popup.geometry("200x150")

        label = tk.Label(zoom_popup, text="Choose the zoom factor")
        label.pack(pady=10)

        # OK and Cancel buttons
        ok_button = tk.Button(zoom_popup, text="OK", command=on_ok)
        ok_button.pack(side="left", padx=20)

        cancel_button = tk.Button(zoom_popup, text="Cancel", command=on_cancel)
        cancel_button.pack(side="right", padx=20)

    def click_info(self, event):
        """Show node metadata on right click (for debugging)."""
        for n in self.tree.nodes:  # check click proximity to existing points
            if ((abs(n.coords[0] - event.x)) < 10) and (
                (abs(n.coords[1] - event.y)) < 10
            ):
                self.canvas.create_text(
                    event.x,
                    event.y,
                    anchor="nw",
                    text=f"d{n.depth}/lri{n.LR_index}/deg{n.root_degree}",
                    fill="white",
                )

    def scroll_start(self, event):
        """Mouse panning start."""
        self.canvas.focus_set()  # allows canvas keybinds; put this in place_node() too
        self.canvas.scan_mark(event.x, event.y)

    def scroll_move(self, event):
        """Mouse panning track."""
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def motion_track(self, event):
        """Mouse position reporting for the statusbar."""
        if str(event.type) == "Motion":
            # convert mouse position to canvas position
            self.canvas.curr_coords = (
                int(self.canvas.canvasx(event.x)),
                int(self.canvas.canvasy(event.y)),
            )

        # update statusbar contents
        self.statusbar.config(
            text=f"{self.canvas.curr_coords}, {self.day_indicator}, {self.override_indicator}, {self.inserting_indicator}, {self.scale_factor}"
        )

    def import_image(self):
        """Query user for an input file and load it onto the canvas."""
        self.path = filedialog.askopenfilename(
            parent=self.base, initialdir="./", title="Select an image file:"
        )
        self.title_label.config(text=f"Tracing {self.path}")
        self.file = Image.open(self.path)

        # Default image without scaling for the first image
        if not self.first_image_imported:
            self.img = ImageTk.PhotoImage(self.file)
            self.ask_zoom_factor()  # Show zoom factor popup only for the first image
            self.first_image_imported = True
        else:
            scaled_image = self.file.resize(
                (
                    int(self.file.width * self.zoom_factor),
                    int(self.file.height * self.zoom_factor),
                ),
                Image.Resampling.LANCZOS,
            )
            self.img = ImageTk.PhotoImage(scaled_image)

        self.frame_id = self.canvas.create_image(0, 0, image=self.img, anchor="nw")

        # create gif iterator for pagination
        self.iterframes = ImageSequence.Iterator(self.file)
        self.frame_index = 0
        self.frame_id = self.canvas.create_image(0, 0, image=self.img, anchor="nw")

        # current tree
        self.tree = Tree(self.path)  # instantiate first tree

        self.history = deque(maxlen=6)  # gets updated on every add_node()

        # Enable buttons and add relevant keybinds
        self.canvas.bind("<Button 1>", self.place_node)

        self.button_save.config(command=self.make_file, state="normal")
        self.canvas.bind("g", self.make_file)

        self.button_next.config(command=self.next_day, state="normal")
        self.canvas.bind("e", self.next_day)

        self.button_prev.config(command=self.previous_day, state="normal")
        self.canvas.bind("q", self.previous_day)

        self.button_undo.config(command=self.undo, state="normal")
        self.canvas.bind("<Control-z>", self.undo)

        self.button_override.config(command=self.override, state="normal")
        self.canvas.bind("r", self.override)

        self.button_insert.config(command=self.insert, state="normal")
        self.canvas.bind("i", self.insert)

        self.button_show.config(command=self.show_tree, state="normal")
        self.canvas.bind("c", self.show_tree)

        self.button_change_root.config(command=self.change_root, state="normal")
        self.canvas.bind("c", self.change_root)

        self.button_zoom_in.config(command=self.zoom_in, state="normal")
        self.canvas.bind("+", self.zoom_in)

        self.button_zoom_out.config(command=self.zoom_out, state="normal")
        self.canvas.bind("-", self.zoom_out)

        # Prompt user to choose zoom factor after importing the first image
        # if not hasattr(self, 'zoom_factor'):
        # self.ask_zoom_factor()

    def change_frame(self, next_index):
        """Move frames in the GIF."""
        try:
            # get next frame from GIF
            new_frame = self.iterframes[next_index]

            # delete current canvas image
            self.canvas.delete(self.frame_id)

            # add the new image
            self.img = ImageTk.PhotoImage(new_frame)
            self.frame_id = self.canvas.create_image(0, 0, image=self.img, anchor="nw")

            # lower it into the background
            self.canvas.tag_lower(self.frame_id)

            # adjust index and menubar
            self.frame_index = next_index
            self.day_indicator = f"Frame #{self.frame_index + 1}"

        except IndexError:
            self.day_indicator = "End of GIF"

    def next_day(self, event=None):
        """Show the next frame in the GIF."""
        self.change_frame(self.frame_index + 1)

    def previous_day(self, event=None):
        """Show the previous frame in the GIF."""
        self.change_frame(self.frame_index - 1)

    def place_node(self, event):
        """Place/select nodes on click."""
        ## TODO error handling: graph components (no parent)
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.canvas.focus_set()

        # check click proximity to existing nodes
        if not self.prox_override:
            for n in self.tree.nodes:
                if ((abs(n.coords[0] - x)) < 10) and ((abs(n.coords[1] - y)) < 10):
                    if not n.is_selected:  # select a nearby unselected point
                        for m in self.tree.nodes:
                            m.deselect()
                        n.select()
                    self.color_nodes()
                    return

        # if inserting, check that root_choice exists (if needed)
        if self.inserting:
            for n in self.tree.nodes:
                if n.is_selected:
                    if len(n.children) > 1:
                        if self.tree.root_choice is None:
                            print(
                                "Please use the right arrow key to choose which root you'd like to insert on."
                            )
                            return

        # place a new point and select it
        idx = self.canvas.create_oval(
            x, y, x + 2, y + 2, width=2, fill="red", outline="red"
        )
        point = Node((x, y), idx, self.canvas, self.tree)

        hologram, draw = self.tree.add_node(point, self.inserting)
        self.history.append(
            hologram
        )  # save tree as it was just before new node was added

        self.tree.index_LRs()

        if self.inserting:
            self.redraw()  # update edges following add_node() above
            for n in self.tree.nodes:  # deselect all other points
                n.deselect()
            self.insert()  # turn off insertion mode after placing new point
        else:
            for n in self.tree.nodes:
                if n.is_selected:
                    self.draw_edge(n, point)
                n.deselect()

        if draw is not None:
            self.draw_edge(draw[0], draw[1])

        point.select()
        self.color_nodes()

        # turn off override mode after placing new point
        if self.prox_override:
            self.override()

        # reset insertion tracking
        self.tree.root_choice = None
        self.highlight_choice = 0

    def override(self, event=None):
        """Override proximity limit on node placement."""
        if self.prox_override:
            self.prox_override = False
            self.override_indicator = ""
            self.button_override.config(state="normal")
        else:
            self.prox_override = True
            self.override_indicator = "override=ON"
            self.button_override.config(state="active")

    def insert(self, event=None):
        """Insert a new middle node between 2 existing nodes."""
        if self.inserting:  # turn off insertion mode
            self.inserting = False
            self.inserting_indicator = ""
            self.button_insert.config(state="normal")
            if self.prox_override:  # turn off override too
                self.override()

            # remove any leftover highlights
            to_clear = set()
            for m in self.tree.nodes:
                if m.is_highlighted:
                    to_clear.add(m)
            self.highlight_nodes(to_clear)

        else:
            selected_count = 0
            for n in self.tree.nodes:
                if n.is_selected:
                    if len(n.children) == 0:
                        print("Warning: can't insert at terminal point")
                        return
                    else:
                        selected_count += 1
            if selected_count > 1:
                print("Warning: can't insert with >1 point selected")
                return

            # turn on insertion mode
            self.inserting = True
            self.inserting_indicator = "inserting=ON"
            self.button_insert.config(state="active")

            # turn on override too
            if not self.prox_override:
                self.override()

    def change_root(self, event=None):
        """Clear current tree, prompt for a new root, and reinitialize."""
        # Destroy all nodes and edges from the canvas
        for node in self.tree.nodes:
            self.canvas.delete(node.shape_val)
        for edge in self.tree.edges:
            self.canvas.delete(edge)

        # Clear the current tree data
        self.tree.clear_tree()

        # Reset necessary states
        self.history.clear()
        self.tree.root_choice = None
        self.highlight_choice = 0
        self.day_indicator = ""

        # Prompt for a new plant ID assignment and create a new tree
        self.tree.popup(self.base)

    # Zoom function
    # zoom in
    def zoom_in(self):
        self.scale_factor *= 1.5  # Increase scale
        self.update_image()
        self.update_statusbar()  # Update the status bar with zoom info

    # Zoom out
    def zoom_out(self):
        self.scale_factor /= 1.5  # Decrease scale
        self.update_image()
        self.update_statusbar()  # Update the status bar with zoom info

    def update_image(self):
        """Update the image on the canvas based on the scale factor."""
        if self.img and self.file:
            # Resize the image based on the scale factor
            scaled_image = self.file.resize(
                (
                    int(self.file.width * self.scale_factor),
                    int(self.file.height * self.scale_factor),
                ),
                Image.Resampling.LANCZOS,  # Use LANCZOS for high-quality downscaling
            )
            self.img = ImageTk.PhotoImage(scaled_image)

            # Update the canvas with the new image
            self.canvas.itemconfig(self.frame_id, image=self.img)

            # Update the scroll region to match the new image size
            self.canvas.config(scrollregion=self.canvas.bbox("all"))

        # Update the status bar with the current zoom level
        self.update_statusbar()

    def update_statusbar(self):
        """Update the status bar text with scale factor and other information."""
        self.statusbar.config(
            text=f"{self.canvas.curr_coords}, {self.day_indicator}, "
            f"{self.override_indicator}, {self.inserting_indicator}, "
            f"Zoom Scale: {self.scale_factor}"
        )

    def draw_edge(self, parent_node, child_node):
        """Draw an edge between 2 nodes, and add it to the tree."""
        # TODO: test that checks if drawn edge matches the data/hierarchy
        if child_node.root_degree == 0:  # PR
            color = "green"
        elif parent_node.root_degree < child_node.root_degree:  # branch point
            if child_node.pedge_color is None:  # nascent LR
                color = self.get_color()
            else:  # existing LR, already indexed (insertion mode)
                color = child_node.pedge_color
        else:  # LR
            color = parent_node.pedge_color

        edge = self.canvas.create_line(
            parent_node.coords[0],
            parent_node.coords[1],
            child_node.coords[0],
            child_node.coords[1],
            fill=color,
            state=f"{self.tree_flag}",
        )
        self.tree.edges.append(edge)
        child_node.pedge = edge
        child_node.pedge_color = color

    def get_color(self):
        """Fetch a new LR color from the palette."""
        palette = [
            # seaborn colorblind
            "#0173B2",  # dark blue
            "#DE8F05",  # orange
            "#029E73",  # green
            "#D55E00",  # red orange
            "#CC78BC",  # violet
            "#CA9161",  # tan
            "#FBAFE4",  # pink
            "#ECE133",  # yellow
            "#56B4E9",  # light blue
        ]
        # 'green', # PR
        # 'red', # selected node
        # 'white', # unselected node

        pos = (self.colors - len(palette)) % len(palette)
        self.colors += 1
        return palette[pos]  # next color

    def undo(self, event=None):
        """Undo the last graph-altering action."""
        ## comment this better
        try:
            previous = self.history.pop()
            for n in self.tree.nodes:
                self.canvas.delete(n.shape_val)
            for e in self.tree.edges:
                self.canvas.delete(e)
            self.tree.edges = []

            self.tree = previous

            for n in self.tree.nodes:
                x = n.coords[0]
                y = n.coords[1]
                if not n.is_selected:
                    n.shape_val = self.canvas.create_oval(
                        x, y, x + 2, y + 2, width=1, fill="white", outline="white"
                    )
                else:
                    n.shape_val = self.canvas.create_oval(
                        x, y, x + 2, y + 2, width=2, fill="red", outline="red"
                    )

            self.redraw()

        except IndexError as e:  # end of history deque
            print(e)
            pass

    def redraw(self):
        """Redraw the current tree's edges."""
        # 1) delete existing tree's edges
        for e in self.tree.edges:
            self.canvas.delete(e)
        self.tree.edges = []

        # 2) redraw it based on new nodes
        for n in self.tree.nodes:
            for m in n.children:
                x = self.canvas.create_line(
                    m.coords[0],
                    m.coords[1],
                    n.coords[0],
                    n.coords[1],
                    fill=m.pedge_color,
                    state=f"{self.tree_flag}",
                )
                self.tree.edges.append(x)

    def show_tree(self, event=None):
        """Toggle visibility of tree edges."""
        if self.tree.is_shown is False:
            self.tree_flag = "normal"
            self.tree.is_shown = True
        else:
            self.tree_flag = "hidden"
            self.tree.is_shown = False

        for e in self.tree.edges:
            self.canvas.itemconfig(e, state=f"{self.tree_flag}")

    def color_nodes(self):
        """Refresh node colors to reflect whether they are selected/deselected."""
        for n in self.tree.nodes:
            if n.is_selected:
                self.canvas.itemconfig(n.shape_val, fill="red", outline="red", width=2)
            else:
                self.canvas.itemconfig(
                    n.shape_val, fill="white", outline="white", width=1
                )

    def find_root(self, n, excluded):
        """Return all the nodes on the root that a node (n) belongs to, except any excluded nodes."""
        # TODO: can probably
        targets = set()

        if len(n.children) > 1:  # n is a branch point, so it belongs to multiple roots
            targets.add(n)  # only highlight it
        else:
            if n.root_degree == 0:  # PR
                for m in self.tree.nodes:
                    if m.root_degree == 0:
                        targets.add(m)
            else:  # LR
                for m in self.tree.nodes:
                    if m.LR_index == n.LR_index:
                        targets.add(m)

        targets.discard(excluded)

        return targets

    def highlight_nodes(self, targets):
        """Highlight/unhighlight a set of nodes."""
        for i in targets:
            if not i.is_highlighted:
                self.canvas.itemconfig(
                    i.shape_val, fill="yellow", outline="yellow", width="2"
                )
                i.is_highlighted = True
            else:  # un-highlight
                self.canvas.itemconfig(
                    i.shape_val, fill="white", outline="white", width="1"
                )
                i.is_highlighted = False

    def cycle_highlights(self, event=None):
        """Cycle thru children of a branch point (for insertion mode)."""
        if self.inserting:
            for n in self.tree.nodes:
                if n.is_selected:
                    # first, clear all current highlights
                    to_clear = set()
                    for m in self.tree.nodes:
                        if m.is_highlighted:
                            to_clear.add(m)
                    self.highlight_nodes(to_clear)

                    # now, highlight the current highlight_choice
                    pos = (self.highlight_choice - len(n.children)) % len(n.children)
                    self.tree.root_choice = n.children[pos]  # save the current choice

                    to_show = set()
                    to_show.add(self.tree.root_choice)
                    self.highlight_nodes(to_show)

                    # get ready for next call
                    self.highlight_choice += 1
        else:
            self.base.bell()

    def EG_highlight_root(self, event=None):
        # if the node belongs to >1 root, skip
        for point in self.tree.nodes:
            if point.is_selected:
                n = point

        if len(n.children) > 1:
            return
        else:
            targets = []

            if n.root_degree == 0:  # highlight PR
                for m in self.tree.nodes:
                    if m.root_degree == 0:
                        targets.append(m)
            else:  # highlight an LR
                # self.tree.index_LRs() ## i don't think we need this here
                for m in self.tree.nodes:
                    if m.LR_index == n.LR_index:
                        targets.append(m)

            for i in targets:
                self.canvas.itemconfig(
                    i.shape_val, fill="green", outline="green", width="2"
                )

    def make_file(self, event=None):
        """Output tree data to file."""
        if self.tree.plant is None:  # get plant ID when called for the first time
            self.tree.popup(self.base)
            if self.tree.plant is None:  # user didn't update ID (pressed cancel)
                return

        self.tree.index_LRs()

        # prepare output file
        source = Path(self.tree.path.replace(" ", "")).stem  # input name, no spaces
        output_name = f"{source}_plant{self.tree.plant}_day{self.frame_index + 1}.json"
        repo_path = Path("./").resolve()
        output_path = repo_path / output_name

        # convert Tree to NX graph
        DG = nx.DiGraph()

        # make ebunches (2-tuples of adjacent nodes)
        ebunches = []
        for node in self.tree.nodes:
            # add nodes w/ positions and LR indices
            DG.add_node(
                node.relcoords,
                pos=node.relcoords,
                LR_index=node.LR_index,
                root_deg=node.root_degree,
            )

            for child in node.children:
                ebunches.append((node.relcoords, child.relcoords))

        DG.add_edges_from(ebunches)
        DG = nx.convert_node_labels_to_integers(DG)

        s = json_graph.adjacency_data(DG)

        scale_metadata = {
            "distance_pixels": float(self.distance_pixels),
            "distance_real": float(self.distance_real),
            "length_unit": self.length_unit,
        }
        s.update(scale_metadata)
        s.setdefault("graph", [])
        s["graph"].extend(
            [
                ("distance_pixels", scale_metadata["distance_pixels"]),
                ("distance_real", scale_metadata["distance_real"]),
                ("length_unit", scale_metadata["length_unit"]),
            ]
        )

        with open(output_path, mode="w") as h:
            json.dump(s, h)
            print(f"wrote to output {output_name}")


class Node:
    """An (x,y,0) point along a root."""

    def __init__(self, coords, shape_val, canvas, tree):
        self.coords = coords  # (x,y) tuple
        self.relcoords = None  # (x,y) relative to root node
        self.shape_val = shape_val  # canvas object ID
        self.is_selected = False
        self.is_visited = False  # for DFS; remember to clear it!
        self.depth = None  # depth of node in the tree, relative to root
        self.children = []
        self.LR_index = None  # each distinct LR has a unique index
        self.root_degree = (
            None  # 0 = PR, 1 = primary LR, 2 = secondary LR, None = not yet determined
        )
        self.is_highlighted = False

        self.pedge = None  # id of parent_node edge incident upon node
        self.pedge_color = None

    def select(self):
        self.is_selected = True

    def deselect(self):
        self.is_selected = False


class Tree:
    """An acyclic, undirected, connected, hierarchical collection of nodes."""

    def __init__(self, path):
        self.nodes = []
        self.edges = []
        self.plant = None  # ID of plant on plate (e.g. A-E, from left to right)
        self.is_shown = True  # toggle display of edges
        self.top = None  # keep track of root node at top of tree
        self.path = path  # path to image source file where tree is being made
        self.num_LRs = 0  # use for indexing
        self.root_choice = None  # which node to use as child when inserting

    def add_node(self, obj, inserting):
        """Add a node to the tree."""
        hologram = copy.deepcopy(self)  # save tree each time a node is to be added

        if self.nodes:  # non-empty
            for n in self.nodes:
                if n.is_selected:
                    obj.depth = n.depth + 1  # child is one level lower
                    obj.relcoords = (
                        (obj.coords[0] - (self.nodes[0].coords[0])),
                        (obj.coords[1] - (self.nodes[0].coords[1])),
                    )

                    if inserting is True:
                        self.insert_child(n, obj)
                        draw = (
                            n,
                            obj,
                        )  # call draw_edge once back at the UI level in place_node()
                    else:
                        self.add_child(n, obj)
                        draw = None

        else:  # if no nodes yet assigned
            obj.depth = 0
            obj.relcoords = (0, 0)
            self.top = obj
            obj.root_degree = 0
            draw = None

        # finally, add to tree (avoid self-assignment)
        self.nodes.append(obj)

        return hologram, draw

    def clear_tree(self):
        """Clear all nodes and edges from the tree."""
        self.nodes = []
        self.edges = []
        self.top = None
        self.num_LRs = 0
        self.root_choice = None

    def popup(self, base):
        """Popup menu for plant ID assignment."""
        top = tk.Toplevel(base)
        top.geometry("350x200")

        label = tk.Label(top, text="Please enter a plant ID:")
        label.pack(side="top", fill="both", expand=True)

        v = tk.StringVar()  # holds plant ID

        # Entry widget for typing the ID
        entry = tk.Entry(top, textvariable=v, font=("Arial", 14))
        entry.pack(pady=20)
        entry.focus_set()  # focus on the entry for convenience

        def updater():
            top.destroy()
            self.plant = v.get()

        ok = tk.Button(top, text="OK", command=updater)
        cancel = tk.Button(top, text="Cancel", command=top.destroy)

        ok.pack(side="left", padx=20, pady=10, expand=True)
        cancel.pack(side="right", padx=20, pady=10, expand=True)

        base.wait_window(top)  # wait for a button to be pressed

    ##########################
    def insert_child(self, current_node, new):
        """Assign child when using insertion mode."""
        if len(current_node.children) == 1:  # easy case
            new.children.append(current_node.children[0])
            del current_node.children[0]
            current_node.children.append(new)

            # if current_node.root_degree == 0:
            #     new.root_degree = 0
            new.root_degree = current_node.root_degree
            new.LR_index = current_node.LR_index
            new.pedge_color = current_node.pedge_color

        else:  # use root_choice
            new.children.append(self.root_choice)
            current_node.children.remove(self.root_choice)
            current_node.children.append(new)

            new.root_degree = self.root_choice.root_degree
            new.LR_index = self.root_choice.LR_index
            new.pedge_color = self.root_choice.pedge_color

        new.children[0].depth += 1
        self.DFS(new.children[0])

    ##########################

    def add_child(self, current_node, new):
        """Assign child in all other cases."""
        if len(current_node.children) == 0:
            if current_node.root_degree == 0:
                new.root_degree = 0

        current_node.children.append(new)

    def DFS(self, root):
        """Walk tree depth-first and increment subtree depths +1. For insertion mode."""
        root.is_visited = True
        for child in root.children:
            if child is not None and child.is_visited is False:
                child.depth += 1
                child.is_visited = True
                self.DFS(child)

        # reset is_visited flags when done!
        for node in self.nodes:
            node.is_visited = False

    def index_LRs(self):
        """Walk tree breadth-first and assign indices to lateral roots."""
        q = Queue()
        q.put(self.top)

        while not q.empty():
            current_node = q.get()
            # arbitrarily, we assign LR indices left-to-right
            # sort by x-coordinate
            current_node_children = sorted(
                current_node.children, key=lambda x: x.relcoords[0]
            )

            for n in current_node_children:
                if n.root_degree is None:  # only index nodes that haven't been already
                    if (
                        len(current_node_children) == 1
                    ):  # then n is part of the same root as current_node
                        n.root_degree = current_node.root_degree
                        if current_node.LR_index is not None:
                            n.LR_index = current_node.LR_index
                    else:  # current_node is a branch point (aka LR found)
                        n.root_degree = current_node.root_degree + 1
                        n.LR_index = self.num_LRs
                        self.num_LRs += 1
                q.put(n)


# Helper functions


class AnalyzerUI(tk.Frame):
    """Analysis mode interface with batch loading."""

    def __init__(self, base):
        super().__init__(base)
        self.base = base
        self.base.geometry("980x650")
        self.base.title("Ariadne: Analyze")

        # Scale is read from each JSON when available.  The fallback dialog is
        # only used for older files that do not carry scale metadata.
        self.length_scale_factor = 1.0
        self.length_scale_unit = "px"

        self.n_samples = 5000
        self.region_factor = 0.5
        self.run_classification = True
        self.enable_3d_analysis = False

        self.batches = []
        self.batch_counter = 0
        self.last_scale_values = None
        self._batch_scale_cache = {}

        self.frame = tk.Frame(self.base)
        self.frame.pack(side="top", fill="both", expand=True)

        self.left_frame = tk.Frame(self.frame, width=760)
        self.left_frame.pack(side="left", fill="y")
        self.left_frame.pack_propagate(False)

        self.batch_rows_frame = tk.Frame(self.left_frame)
        self.batch_rows_frame.pack(side="top", fill="x", padx=10, pady=(12, 4))

        self.add_batch_button = tk.Button(
            self.left_frame, text="+", width=3, command=self.add_batch_row
        )
        self.add_batch_button.pack(side="top", anchor="w", padx=10, pady=(0, 8))

        self.options_frame = tk.LabelFrame(
            self.left_frame, text="Analysis options", padx=8, pady=6
        )
        self.options_frame.pack(side="top", fill="x", padx=10, pady=4)

        self.enable_3d_var = tk.BooleanVar(value=False)
        self.run_classification_var = tk.BooleanVar(value=True)
        self.run_clustering_var = tk.BooleanVar(value=True)
        self.region_factor_var = tk.StringVar(
            value=f"{self.region_factor:g}"
        )
        self.n_samples_var = tk.StringVar(value=str(self.n_samples))
        tk.Checkbutton(
            self.options_frame,
            text="-> Add path tortuosity to Pareto (3D, slower)",
            variable=self.enable_3d_var,
            command=self._sync_options,
        ).pack(anchor="w")

        classification_row = tk.Frame(self.options_frame)
        classification_row.pack(anchor="w", fill="x")
        tk.Checkbutton(
            classification_row,
            text="-> Run region classification",
            variable=self.run_classification_var,
            command=self._sync_options,
        ).pack(side="left")
        tk.Label(classification_row, text="radius").pack(
            side="left", padx=(10, 2)
        )
        self.region_factor_entry = tk.Entry(
            classification_row,
            textvariable=self.region_factor_var,
            width=6,
        )
        self.region_factor_entry.pack(side="left")
        tk.Label(classification_row, text="samples").pack(
            side="left", padx=(10, 2)
        )
        self.n_samples_entry = tk.Entry(
            classification_row,
            textvariable=self.n_samples_var,
            width=8,
        )
        self.n_samples_entry.pack(side="left")
        tk.Label(
            self.options_frame,
            text=(
                "radius = proportion of scaling distance to front; "
                "samples = number of semi-random trees"
            ),
            fg="#555555",
            anchor="w",
            justify="left",
            wraplength=700,
        ).pack(anchor="w", padx=(18, 0))

        self.clustering_check = tk.Checkbutton(
            self.options_frame,
            text="-> Run clustering analysis (single batch only)",
            variable=self.run_clustering_var,
            command=self._sync_options,
        )
        self.clustering_check.pack(anchor="w")
        self.analysis_mode_label = tk.Label(
            self.options_frame,
            text="",
            fg="#555555",
            justify="left",
            anchor="w",
            wraplength=700,
        )
        self.analysis_mode_label.pack(anchor="w", pady=(3, 0))

        self.run_button = tk.Button(
            self.left_frame,
            text="Run analysis",
            command=self.run_analysis,
        )
        self.run_button.pack(side="top", anchor="w", padx=10, pady=(10, 4))

        self.right_frame = tk.Frame(self.frame)
        self.right_frame.pack(
            side="right", fill="both", expand=True, padx=10, pady=10
        )

        self.output_info = "Loaded batches:"
        self.output = tk.Label(
            self.right_frame,
            text=self.output_info,
            anchor="nw",
            justify="left",
        )
        self.output.pack(side="top", fill="both", expand=True)

        self.add_batch_row()
        self._refresh_batch_output()

    def _sync_options(self):
        self.enable_3d_analysis = self.enable_3d_var.get()
        self.run_classification = self.run_classification_var.get()
        self.run_clustering = self.run_clustering_var.get()
        config.enable_3d_analysis = self.enable_3d_analysis
        state = "normal" if self.run_classification else "disabled"
        if hasattr(self, "region_factor_entry"):
            self.region_factor_entry.config(state=state)
            self.n_samples_entry.config(state=state)
        self._refresh_analysis_mode()

    def _read_region_settings(self):
        """Validate the region-classification parameters from the UI."""
        if not self.run_classification_var.get():
            return True
        try:
            region_factor = float(self.region_factor_var.get())
            n_samples = int(self.n_samples_var.get())
        except ValueError:
            messagebox.showerror(
                "Invalid classification settings",
                "Enter numeric values for the radius and the number of "
                "semi-random samples.",
            )
            return False
        if (
            not np.isfinite(region_factor)
            or region_factor <= 0
            or region_factor > 1
        ):
            messagebox.showerror(
                "Invalid radius",
                "The radius must be a proportion between 0 and 1.",
            )
            return False
        if n_samples <= 0:
            messagebox.showerror(
                "Invalid sample count",
                "The number of semi-random samples must be a positive "
                "integer.",
            )
            return False
        self.region_factor = region_factor
        self.n_samples = n_samples
        return True

    def _refresh_analysis_mode(self):
        loaded = [batch for batch in self.batches if batch["paths"]]
        if len(loaded) <= 1:
            self.clustering_check.config(state="normal")
            if len(loaded) == 0:
                text = (
                    "Load one batch for optional clustering, or multiple "
                    "batches for automatic PERMANOVA/PERMDISP."
                )
            elif self.run_clustering_var.get():
                text = "Single batch: clustering analysis enabled."
            else:
                text = "Single batch: clustering analysis disabled."
        else:
            self.clustering_check.config(state="disabled")
            text = (
                "Multiple batches: PERMANOVA/PERMDISP will run "
                "automatically."
            )
        self.analysis_mode_label.config(text=text)

    def add_batch_row(self):
        row_data = {
            "paths": [],
            "name_var": tk.StringVar(),
            "min_var": tk.StringVar(),
            "status_var": tk.StringVar(value="No files loaded"),
            "min_length": None,
            "multiple_base_connections_var": tk.BooleanVar(value=False),
            "multiple_base_connections_detected": False,
            "scale_values": None,
            "file_scales": {},
            "preanalysis_min_length": None,
            "scale_cache_key": f"batch_row_{self.batch_counter}",
        }
        row = tk.Frame(self.batch_rows_frame)
        row.pack(side="top", fill="x", pady=3)

        load_button = tk.Button(
            row,
            text="Load batch",
            command=lambda data=row_data: self.load_batch(data),
        )
        load_button.pack(side="left")

        tk.Label(row, text="Batch name").pack(side="left", padx=(8, 2))
        tk.Entry(
            row, textvariable=row_data["name_var"], width=16
        ).pack(side="left")

        tk.Label(row, text="Minimal Length (cm)").pack(
            side="left", padx=(8, 2)
        )
        tk.Entry(
            row, textvariable=row_data["min_var"], width=8
        ).pack(side="left")

        multiple_base_connections_check = tk.Checkbutton(
            row,
            text="Multiple connections to root base",
            variable=row_data["multiple_base_connections_var"],
            command=self._refresh_batch_output,
        )
        multiple_base_connections_check.pack(side="left", padx=(8, 2))

        tk.Label(
            row,
            textvariable=row_data["status_var"],
            anchor="w",
        ).pack(side="left", padx=8, fill="x", expand=True)

        row_data["row"] = row
        row_data["button"] = load_button
        row_data["multiple_base_connections_check"] = multiple_base_connections_check
        self.batches.append(row_data)
        self.batch_counter += 1

        row_data["name_var"].trace_add(
            "write", lambda *_: self._refresh_batch_output()
        )
        row_data["min_var"].trace_add(
            "write", lambda *_: self._refresh_batch_output()
        )
        row_data["multiple_base_connections_var"].trace_add(
            "write", lambda *_: self._refresh_batch_output()
        )
        return row_data

    def load_batch(self, row_data):
        name = row_data["name_var"].get().strip()
        if name and any(
            other is not row_data
            and other["name_var"].get().strip() == name
            for other in self.batches
        ):
            messagebox.showerror(
                "Duplicate batch", f"Batch '{name}' already exists."
            )
            return

        paths = filedialog.askopenfilenames(
            parent=self.base,
            initialdir="./",
            title=(
                "Select JSON files for batch "
                f"'{name or '(unnamed)'}':"
            ),
        )
        if not paths:
            return

        paths = self._filter_batch_paths(paths)
        if not paths:
            messagebox.showinfo(
                "No JSON files",
                "The selection contained only macOS metadata files. "
                "Please select the RSA JSON files.",
                parent=self.base,
            )
            return

        previous_status = row_data["status_var"].get()
        self.base.config(cursor="watch")
        try:
            ok = self._preanalyze_batch(
                row_data, paths, self._row_label(row_data)
            )
        finally:
            self.base.config(cursor="")

        if not ok:
            row_data["status_var"].set(previous_status)
            return

        row_data["paths"] = list(paths)
        self._refresh_batch_output()

    def _refresh_batch_output(self):
        lines = ["Loaded batches:"]
        for index, batch in enumerate(self.batches, 1):
            name = batch["name_var"].get().strip() or "(unnamed)"
            count = len(batch["paths"])
            minimum_text = batch["min_var"].get().strip()
            if not minimum_text:
                minimum = batch["min_length"]
                minimum_text = (
                    f"{minimum:g}" if minimum is not None else "—"
                )
            multiple_base_connections_text = (
                " · multiple connections to root base"
                if batch["multiple_base_connections_var"].get()
                else ""
            )
            lines.append(
                f"{index}. {name} — {count} file(s) — "
                f"minimal length {minimum_text} cm{multiple_base_connections_text}"
            )
        self.output_info = "\n".join(lines)
        self.output.config(text=self.output_info)
        self._refresh_analysis_mode()

    def _scale_metadata(self, data):
        candidates = [data]
        graph_attrs = data.get("graph")
        if isinstance(graph_attrs, list):
            combined = {}
            for item in graph_attrs:
                if isinstance(item, dict):
                    combined.update(item)
                elif (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                ):
                    combined[str(item[0])] = item[1]
            if combined:
                candidates.append(combined)
        for source in candidates:
            pixels = source.get("distance_pixels")
            real = source.get("distance_real")
            unit = source.get("length_unit")
            if pixels is None or real is None or unit is None:
                continue
            try:
                pixels = float(pixels)
                real = float(real)
            except (TypeError, ValueError):
                continue
            unit = str(unit).strip()
            if (
                pixels > 0
                and real > 0
                and unit
                and unit.lower() in UNIT_TO_CM
            ):
                return pixels, real, unit
        return None

    def _set_scale_values(self, pixels, real, unit):
        self.distance_pixels = float(pixels)
        self.distance_real = float(real)
        self.length_unit = str(unit).strip()
        self.length_scale_factor = self.distance_real / self.distance_pixels
        self.length_scale_unit = self.length_unit
        self.last_scale_values = (
            self.distance_pixels,
            self.distance_real,
            self.length_unit,
        )
        config.length_scale_factor = self.length_scale_factor
        config.length_scale_unit = self.length_scale_unit

    def apply_scale_from_data(self, data):
        metadata = self._scale_metadata(data)
        if metadata is None:
            return False
        self._set_scale_values(*metadata)
        return True

    def min_length_in_pixels(self, min_length_cm):
        """Convert a batch minimum length in cm to graph pixels."""
        if min_length_cm is None:
            return None
        unit = getattr(self, "length_unit", "").strip().lower()
        if unit not in UNIT_TO_CM:
            raise ValueError(
                f"Cannot convert cm to pixels: unsupported unit '{unit}'."
            )
        pixels = float(getattr(self, "distance_pixels", 0.0))
        real = float(getattr(self, "distance_real", 0.0))
        if pixels <= 0 or real <= 0:
            raise ValueError("Invalid JSON scale metadata.")
        real_cm = real * UNIT_TO_CM[unit]
        if real_cm <= 0:
            raise ValueError("Invalid real-unit scale.")
        return float(min_length_cm) / real_cm * pixels

    def _pixels_to_cm(self, length_px, scale):
        """Convert a graph length in pixels to cm using a scale tuple."""
        pixels, real, unit = scale
        unit_key = str(unit).strip().lower()
        if unit_key not in UNIT_TO_CM:
            raise ValueError(f"Unsupported length unit '{unit}'.")
        pixels = float(pixels)
        real = float(real)
        if pixels <= 0 or real <= 0:
            raise ValueError("Invalid JSON scale metadata.")
        return float(length_px) * real * UNIT_TO_CM[unit_key] / pixels

    def _row_label(self, row_data):
        """Return a human-readable label for a batch row."""
        index = self.batches.index(row_data) + 1
        name = row_data["name_var"].get().strip()
        return name or f"batch {index}"

    def _filter_batch_paths(self, paths):
        """Drop macOS metadata files that are not Ariadne JSONs."""
        return [
            path
            for path in paths
            if not Path(path).name.startswith(".__")
            and "__MACOSX" not in Path(path).parts
        ]

    def _preanalyze_batch(self, row_data, paths, batch_label):
        """Read a batch once, fill its minimal length, and detect multiple connections to the root base.

        The scale is demanded here, before the batch is accepted, so the
        minimal-lateral length can be reported in cm.  Every file is kept in
        ``row_data["file_scales"]`` for the later analysis pass.
        """
        file_scales = {}
        fallback_scale = None
        min_length_cm = float("inf")
        multiple_base_connections_hits = 0
        valid_files = 0

        for index, json_file in enumerate(paths, 1):
            graph_name = Path(json_file).name
            row_data["status_var"].set(
                f"Pre-analyzing {index}/{len(paths)}..."
            )
            self.base.update_idletasks()

            try:
                with open(json_file, mode="r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except Exception as error:
                messagebox.showerror(
                    "Invalid JSON",
                    f"Could not read {graph_name}:\n{error}",
                    parent=self.base,
                )
                return False

            if (
                not isinstance(data, dict)
                or "nodes" not in data
                or "adjacency" not in data
            ):
                messagebox.showerror(
                    "Invalid File Format",
                    f"{graph_name} is not an Ariadne tracer JSON file.",
                    parent=self.base,
                )
                return False

            try:
                graph = json_graph.adjacency_graph(data)
                if graph.is_directed():
                    graph = graph.to_undirected()
                if 0 not in graph:
                    raise ValueError("root base node 0 is missing")
                min_lateral_px = pf.get_min_lateral_length(
                    graph, factor=1.0
                )
            except Exception as error:
                messagebox.showerror(
                    "Pre-analysis failed",
                    f"Could not measure {graph_name}:\n{error}",
                    parent=self.base,
                )
                return False

            if (
                not np.isfinite(min_lateral_px)
                or min_lateral_px <= 0
            ):
                messagebox.showerror(
                    "Pre-analysis failed",
                    f"No valid lateral-root length found in {graph_name}.",
                    parent=self.base,
                )
                return False

            scale = self._scale_metadata(data)
            if scale is None:
                scale = file_scales.get(json_file) or fallback_scale
            if scale is None:
                answer = self.ask_missing_scale(
                    graph_name,
                    batch_name=batch_label,
                    cache_key=row_data["scale_cache_key"],
                )
                if not answer:
                    messagebox.showinfo(
                        "Scale required",
                        "Batch load cancelled because scaling data is "
                        "required to measure the minimal lateral root.",
                        parent=self.base,
                    )
                    return False
                scale = (
                    answer["pixels"],
                    answer["real"],
                    answer["unit"],
                )
                if answer.get("apply_to_batch"):
                    fallback_scale = scale
                    row_data["scale_values"] = scale
            file_scales[json_file] = scale

            try:
                file_min_cm = self._pixels_to_cm(
                    min_lateral_px, scale
                )
            except ValueError as error:
                messagebox.showerror(
                    "Invalid scale",
                    f"{graph_name}: {error}",
                    parent=self.base,
                )
                return False
            if not np.isfinite(file_min_cm) or file_min_cm <= 0:
                messagebox.showerror(
                    "Pre-analysis failed",
                    f"Invalid minimal lateral length for {graph_name}.",
                    parent=self.base,
                )
                return False

            min_length_cm = min(min_length_cm, file_min_cm)
            valid_files += 1
            if graph.degree(0) > 1:
                multiple_base_connections_hits += 1

        if valid_files == 0:
            messagebox.showerror(
                "Pre-analysis failed",
                "No valid JSON files were loaded.",
                parent=self.base,
            )
            return False

        row_data["file_scales"] = file_scales
        row_data["scale_values"] = fallback_scale
        row_data["preanalysis_min_length"] = float(min_length_cm)
        row_data["multiple_base_connections_detected"] = multiple_base_connections_hits > 0
        row_data["min_length"] = float(min_length_cm)
        row_data["min_var"].set(f"{min_length_cm:.6g}")
        row_data["multiple_base_connections_var"].set(multiple_base_connections_hits > 0)

        row_data["status_var"].set(f"{valid_files} file(s) ready")
        return True

    def ask_missing_scale(self, graph_name, batch_name=None, cache_key=None):
        """Fallback scale dialog for old JSON files without metadata.

        The fields are prefilled from the previous scale entry.  When
        ``batch_name`` is provided, the user can apply one scale to every
        remaining file in that batch.  ``cache_key`` identifies that batch
        in the scale cache; it defaults to ``batch_name``.
        """
        scale_win = tk.Toplevel(self.base)
        scale_win.title("Set Scale")
        scale_win.geometry("410x330")
        scale_win.grab_set()
        result = {"ok": False}

        tk.Label(
            scale_win,
            text=f"Scale missing in {graph_name}. Enter it once:",
        ).pack(pady=(8, 3))
        if batch_name:
            tk.Label(
                scale_win,
                text=f"Batch: {batch_name}",
                font=("TkDefaultFont", 9, "bold"),
            ).pack(pady=(0, 4))

        tk.Label(scale_win, text="Distance in pixels:").pack(pady=3)
        pixels_entry = tk.Entry(scale_win)
        pixels_entry.pack(pady=3)
        tk.Label(scale_win, text="Distance in real units:").pack(pady=3)
        real_entry = tk.Entry(scale_win)
        real_entry.pack(pady=3)
        tk.Label(scale_win, text="Unit of length (e.g. cm, mm):").pack(pady=3)
        unit_entry = tk.Entry(scale_win)
        unit_entry.pack(pady=3)

        if self.last_scale_values is not None:
            last_pixels, last_real, last_unit = self.last_scale_values
            pixels_entry.insert(0, f"{last_pixels:g}")
            real_entry.insert(0, f"{last_real:g}")
            unit_entry.insert(0, last_unit)
        else:
            unit_entry.insert(0, "cm")

        apply_to_batch_var = tk.BooleanVar(value=False)
        if batch_name:
            tk.Checkbutton(
                scale_win,
                text="Apply same scale to the rest of the batch",
                variable=apply_to_batch_var,
            ).pack(pady=(6, 2))

        def submit():
            try:
                pixels = float(pixels_entry.get())
                real = float(real_entry.get())
                unit = unit_entry.get().strip()
                if pixels <= 0 or real <= 0 or not unit:
                    raise ValueError(
                        "Enter positive distances and a non-empty unit."
                    )
                if unit.lower() not in UNIT_TO_CM:
                    supported = ", ".join(
                        sorted(
                            {
                                key
                                for key in UNIT_TO_CM
                                if key.isascii()
                            }
                        )
                    )
                    raise ValueError(
                        f"Unsupported unit '{unit}'. Use one of: {supported}."
                    )
            except ValueError as error:
                messagebox.showerror(
                    "Invalid scale",
                    str(error),
                    parent=scale_win,
                )
                return
            result.update(
                ok=True,
                pixels=pixels,
                real=real,
                unit=unit,
                apply_to_batch=apply_to_batch_var.get(),
            )
            scale_win.destroy()

        def cancel():
            scale_win.destroy()

        button_frame = tk.Frame(scale_win)
        button_frame.pack(pady=8)
        tk.Button(button_frame, text="OK", width=10, command=submit).pack(
            side=tk.LEFT, padx=5
        )
        tk.Button(button_frame, text="Cancel", width=10, command=cancel).pack(
            side=tk.LEFT, padx=5
        )

        self.base.wait_window(scale_win)
        if not result["ok"]:
            return False
        self._set_scale_values(
            result["pixels"], result["real"], result["unit"]
        )
        cache_key = cache_key or batch_name
        if cache_key and result.get("apply_to_batch"):
            self._batch_scale_cache[cache_key] = (
                result["pixels"],
                result["real"],
                result["unit"],
            )
        return result

    def _ensure_plotly_runtime(self):
        """Write plotly.min.js next to the generated multivariate HTML."""
        destination = self.output_path / "plotly.min.js"
        if destination.exists():
            return
        from plotly.offline import get_plotlyjs

        destination.write_text(get_plotlyjs(), encoding="utf-8")

    def _run_clustering_analysis(self, points, batch_name, timestamp):
        from ariadne_roots import quantify_cos

        if len(points) < 3:
            return (
                "Clustering skipped: fewer than 3 valid common-objective "
                "points."
            )
        features = [
            [point["L_norm"], point["D_norm"]] for point in points
        ]
        result = quantify_cos.ward_cluster(
            features,
            n_clusters=None,
            k_range=(2, min(8, len(points) - 1)),
            standardize=False,
        )
        self._ensure_plotly_runtime()
        safe_batch = re.sub(r"[^A-Za-z0-9._-]+", "_", batch_name)
        destination = (
            self.output_path / f"clustering_{safe_batch}_{timestamp}.html"
        )
        quantify_cos.write_clustering_html(
            result,
            destination,
            tree_payloads=[point["payload"] for point in points],
            tree_titles=[
                f"{point['sample']} · {point['batch']}"
                for point in points
            ],
            sample_labels=[point["sample"] for point in points],
            group_labels=[point["batch"] for point in points],
            x_label="L / L_best",
            y_label="(D/N) / D_sat",
            title=f"Clustering — {batch_name}",
            subtitle=(
                "Ward clustering in the raw excess-over-best objective "
                "space. Click a cluster to toggle it; double-click to "
                "isolate. RSA hover; hold left click for 3×."
            ),
        )
        return f"Clustering output: {destination.name}"

    def _run_permanova_analysis(self, points, timestamp):
        from ariadne_roots import quantify_cos

        groups = [point["batch"] for point in points]
        if len(set(groups)) < 2:
            return (
                "PERMANOVA/PERMDISP skipped: fewer than two valid batches."
            )
        group_counts = {}
        for group in groups:
            group_counts[group] = group_counts.get(group, 0) + 1
        if min(group_counts.values()) < 2:
            return (
                "PERMANOVA/PERMDISP skipped: each batch needs at least "
                "two valid points."
            )
        features = [
            [point["L_norm"], point["D_norm"]] for point in points
        ]
        sample_ids = [
            f"{point['batch']} · {point['sample']}" for point in points
        ]
        result = quantify_cos.run_permanova_permdisp(
            features,
            groups,
            ids=sample_ids,
            metric="euclidean",
            permutations=999,
            seed=42,
            alpha=0.05,
            standardize=False,
            pairwise=True,
        )
        self._ensure_plotly_runtime()
        destination = self.output_path / f"permanova_{timestamp}.html"
        quantify_cos.write_permanova_html(
            result,
            destination,
            tree_payloads=[point["payload"] for point in points],
            tree_titles=[
                f"{point['sample']} · {point['batch']}"
                for point in points
            ],
            sample_labels=sample_ids,
            title="PERMANOVA / PERMDISP — batches in the common objective space",
            subtitle=(
                "Euclidean distances on L/L_best and (D/N)/D_sat; "
                "no PCA/PCoA. Click a batch to toggle it; double-click "
                "to isolate. RSA hover; hold left click for 3×."
            ),
        )
        return f"PERMANOVA/PERMDISP output: {destination.name}"

    def _run_multivariate_analysis(self, batches, points, timestamp):
        if not points:
            return (
                "No valid common-objective points were available for "
                "clustering or PERMANOVA/PERMDISP."
            )
        if len(batches) == 1:
            if not self.run_clustering_var.get():
                return "Single batch: clustering analysis skipped."
            batch_name = (
                batches[0].get("resolved_name")
                or batches[0]["name_var"].get().strip()
                or "Batch 1"
            )
            return self._run_clustering_analysis(
                points, batch_name, timestamp
            )
        return self._run_permanova_analysis(points, timestamp)

    def run_analysis(self):
        """Analyze every loaded batch with excess-over-best fronts."""
        batches = [batch for batch in self.batches if batch["paths"]]
        if not batches:
            messagebox.showerror(
                "No batches", "Load at least one batch before running analysis."
            )
            return

        if len(batches) > 1 and any(
            not batch["name_var"].get().strip() for batch in batches
        ):
            messagebox.showerror(
                "Batch name required", "Enter a batch name first."
            )
            return

        resolved_batches = []
        seen_names = set()
        for index, batch in enumerate(batches, 1):
            name = batch["name_var"].get().strip() or f"Batch {index}"
            if name in seen_names:
                messagebox.showerror(
                    "Duplicate batch",
                    f"Batch '{name}' already exists.",
                )
                return
            seen_names.add(name)

            min_text = batch["min_var"].get().strip()
            min_length = None
            if min_text:
                try:
                    min_length = float(min_text)
                except ValueError:
                    min_length = None
            if min_length is None:
                min_length = batch.get("preanalysis_min_length")
            # Zero is deliberately allowed for exploratory fronts. It
            # relaxes the nude-zone constraint but does not change the binary
            # topology: the generator may only add zero-length edges and
            # coincident nodes.
            if (
                min_length is None
                or not np.isfinite(min_length)
                or min_length < 0
            ):
                messagebox.showerror(
                    "Minimal length required",
                    f"Enter a non-negative minimal length for batch "
                    f"'{name}'.",
                )
                return

            batch["resolved_name"] = name
            batch["resolved_min_length"] = float(min_length)
            batch["min_length"] = float(min_length)
            resolved_batches.append(batch)

        self._sync_options()
        if not self._read_region_settings():
            return

        if self.enable_3d_analysis and any(
            batch["multiple_base_connections_var"].get() for batch in resolved_batches
        ):
            messagebox.showwarning(
                "3D analysis skipped",
                "The 3D path-tortuosity Pareto analysis does not support "
                "multiple connections to the root base and will be "
                "skipped for those batches.",
            )

        output_folder = filedialog.askdirectory(
            parent=self.base,
            initialdir="./",
            title="Select output folder for analysis results:",
            mustexist=True,
        )
        if not output_folder:
            return
        self.output_path = Path(output_folder)

        self._batch_scale_cache = {}
        self.run_button.config(state="disabled")
        self.add_batch_button.config(state="disabled")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_rsa_dest = self.output_path / f"report_rsa_{timestamp}.csv"
        report_pareto_dest = self.output_path / f"report_pareto_{timestamp}.csv"
        report_3d_dest = self.output_path / f"report_3d_{timestamp}.csv"

        total_files = sum(len(batch["paths"]) for batch in batches)
        file_index = 0
        analysis_points = []
        rsa_writer = None
        pareto_writer = None
        report_3d_writer = None
        rsa_handle = open(report_rsa_dest, "w", encoding="utf-8", newline="")
        pareto_handle = open(
            report_pareto_dest, "w", encoding="utf-8", newline=""
        )
        report_3d_handle = None

        try:
            for batch in resolved_batches:
                batch_name = batch["resolved_name"]
                safe_batch = re.sub(r"[^A-Za-z0-9._-]+", "_", batch_name)
                min_length_cm = batch["resolved_min_length"]
                multiple_base_connections = bool(batch["multiple_base_connections_var"].get())
                run_3d = self.enable_3d_analysis and not multiple_base_connections

                for json_file in batch["paths"]:
                    file_index += 1
                    graph_name = Path(json_file).name
                    graph_name_noext = Path(graph_name).stem
                    prefix = f"{safe_batch}_{graph_name_noext}"
                    pareto_path = self.output_path / f"{prefix}_pareto.png"
                    pareto_3d_path = self.output_path / f"{prefix}_pareto_3d.png"
                    sampling_path = self.output_path / f"{prefix}_sampling.html"

                    self._start_file_progress(
                        file_index, total_files, graph_name
                    )

                    with open(json_file, mode="r", encoding="utf-8") as handle:
                        data = json.load(handle)

                    if (
                        not isinstance(data, dict)
                        or "nodes" not in data
                        or "adjacency" not in data
                    ):
                        messagebox.showerror(
                            "Invalid File Format",
                            f"{graph_name} is not an Ariadne tracer JSON file.",
                        )
                        continue

                    if not self.apply_scale_from_data(data):
                        cached_scale = (
                            batch.get("file_scales", {}).get(json_file)
                            or batch.get("scale_values")
                            or self._batch_scale_cache.get(batch_name)
                        )
                        if cached_scale is not None:
                            self._set_scale_values(*cached_scale)
                        elif not self.ask_missing_scale(
                            graph_name,
                            batch_name=batch_name,
                            cache_key=batch["scale_cache_key"],
                        ):
                            messagebox.showerror(
                                "Scale required",
                                f"Scale is missing in {graph_name}.",
                            )
                            continue

                    try:
                        min_length_pixels = self.min_length_in_pixels(
                            min_length_cm
                        )
                    except ValueError as error:
                        messagebox.showerror("Invalid scale", str(error))
                        continue

                    graph = json_graph.adjacency_graph(data)
                    hover_trees = {}

                    try:
                        (
                            results,
                            front,
                            randoms,
                            results_3d,
                            front_3d,
                            randoms_3d,
                        ) = self._run_in_background(
                            analyze,
                            graph,
                            enable_3d=run_3d,
                            n_random=500,
                            tree_payloads=hover_trees,
                            min_length=min_length_pixels,
                            multiple_base_connections=multiple_base_connections,
                            phase_label="Computing excess-best front...",
                            indeterminate=True,
                        )
                    except Exception:
                        logging.exception(
                            "Analysis failed for %s", graph_name
                        )
                        messagebox.showerror(
                            "Analysis failed",
                            f"Could not analyze {graph_name}. See the log.",
                        )
                        continue

                    if self.run_classification:
                        try:
                            sampling_results = self._run_in_background(
                                quantify.classify_region,
                                graph.to_undirected(),
                                front,
                                [
                                    results["Total root length"],
                                    results["Travel distance"],
                                ],
                                n_samples=self.n_samples,
                                region_factor=self.region_factor,
                                save_html_path=sampling_path,
                                scale_factor=self.length_scale_factor,
                                unit=self.length_scale_unit,
                                min_length=min_length_pixels,
                                multiple_base_connections=multiple_base_connections,
                                verbose=False,
                                phase_label="Generating semi-random trees...",
                                indeterminate=False,
                                uses_progress=True,
                            )
                        except Exception:
                            logging.exception(
                                "Region classification failed for %s",
                                graph_name,
                            )
                            sampling_results = {
                                field: None
                                for field in quantify.REGION_CLASSIFICATION_FIELDS
                            }
                        results.update(sampling_results)

                    rsa_results, pareto_results = (
                        split_analysis_results(results)
                    )
                    rsa_results["filename"] = graph_name_noext
                    pareto_results["filename"] = graph_name_noext

                    scaled_rsa = scaling.apply_scaling_transformation(
                        rsa_results, self.length_scale_factor
                    )
                    scaled_pareto = scaling.apply_scaling_transformation(
                        pareto_results, self.length_scale_factor
                    )
                    batch_fields = {
                        "batch": batch_name,
                        "batch_min_length_cm": min_length_cm,
                        "min_length_pixels": min_length_pixels,
                    }
                    scaled_rsa.update(batch_fields)
                    scaled_pareto.update(batch_fields)

                    # Common objective space: straightened length over the
                    # Steiner front corner, and straightened average travel
                    # over the Satellite front corner.
                    try:
                        length_actual = float(
                            pareto_results[
                                "Total root length (straightened)"
                            ]
                        )
                        travel_actual = float(
                            pareto_results[
                                "Average travel distance (straightened)"
                            ]
                        )
                        steiner_length = float(
                            pareto_results["Steiner_length"]
                        )
                        satellite_distance = float(
                            pareto_results["Satellite_distance"]
                        )
                        actual_payload = hover_trees.get("actual")
                        if (
                            actual_payload
                            and np.isfinite(length_actual)
                            and np.isfinite(travel_actual)
                            and np.isfinite(steiner_length)
                            and np.isfinite(satellite_distance)
                            and steiner_length > 0
                            and satellite_distance > 0
                        ):
                            analysis_points.append(
                                {
                                    "batch": batch_name,
                                    "sample": graph_name_noext,
                                    "L_norm": length_actual / steiner_length,
                                    "D_norm": travel_actual / satellite_distance,
                                    "payload": actual_payload,
                                }
                            )
                    except (KeyError, TypeError, ValueError):
                        logging.exception(
                            "Could not collect objective-space point for %s",
                            graph_name,
                        )

                    if rsa_writer is None:
                        rsa_writer = csv.DictWriter(
                            rsa_handle, fieldnames=list(scaled_rsa.keys())
                        )
                        rsa_writer.writeheader()
                    rsa_writer.writerow(scaled_rsa)

                    if pareto_writer is None:
                        pareto_writer = csv.DictWriter(
                            pareto_handle,
                            fieldnames=list(scaled_pareto.keys()),
                        )
                        pareto_writer.writeheader()
                    pareto_writer.writerow(scaled_pareto)

                    if run_3d:
                        scaled_3d = scaling.apply_scaling_transformation(
                            results_3d, self.length_scale_factor
                        )
                        scaled_3d.update(batch_fields)
                        if report_3d_handle is None:
                            report_3d_handle = open(
                                report_3d_dest,
                                "w",
                                encoding="utf-8",
                                newline="",
                            )
                        if report_3d_writer is None:
                            report_3d_writer = csv.DictWriter(
                                report_3d_handle,
                                fieldnames=list(scaled_3d.keys()),
                            )
                            report_3d_writer.writeheader()
                        report_3d_writer.writerow(scaled_3d)

                    config.length_scale_factor = self.length_scale_factor
                    config.length_scale_unit = self.length_scale_unit
                    quantify.plot_all(
                        front,
                        [
                            results["Total root length"],
                            results["Travel distance"],
                        ],
                        randoms,
                        results["Total root length (random)"],
                        results["Travel distance (random)"],
                        pareto_path,
                        hover_trees=hover_trees,
                    )
                    if run_3d:
                        quantify.plot_all_3d(
                            front_3d,
                            [
                                results_3d["Total root length"],
                                results_3d["Travel distance"],
                                results_3d["Path tortuosity"],
                            ],
                            randoms_3d,
                            results_3d["Total root length (random)"],
                            results_3d["Travel distance (random)"],
                            results_3d["Path tortuosity (random)"],
                            pareto_3d_path,
                        )

                    self._finish_file_progress()
        finally:
            rsa_handle.close()
            pareto_handle.close()
            if report_3d_handle is not None:
                report_3d_handle.close()
            self._close_loading_window()
            self.run_button.config(state="normal")
            self.add_batch_button.config(state="normal")

        multivariate_note = ""
        try:
            multivariate_note = self._run_multivariate_analysis(
                batches, analysis_points, timestamp
            )
        except Exception as error:
            logging.exception("Multivariate analysis failed")
            multivariate_note = f"Multivariate analysis failed: {error}"
            messagebox.showerror(
                "Multivariate analysis failed",
                str(error),
                parent=self.base,
            )

        messagebox.showinfo(
            "Analysis Complete",
            f"Processed {file_index} file(s) from {len(batches)} batch(es).\n\n"
            f"{multivariate_note}\n\n"
            f"Output folder: {self.output_path}",
        )

    def ask_scale(self, initial=False):
        """Pop up window to set scale and analysis parameters.

        Args:
            initial: True for the startup dialog. On cancel, the startup dialog
                restores defaults; the settings dialog leaves current values
                unchanged.
        """
        # Create custom popup window
        scale_win = tk.Toplevel(self.base)
        scale_win.title("Set Scale" if initial else "Analysis Settings")
        scale_win.geometry("350x610")
        scale_win.grab_set()  # make popup modal

        # Labels + Entries
        tk.Label(scale_win, text="Distance in pixels:").pack(pady=5)
        pixels_entry = tk.Entry(scale_win)
        if not initial:
            pixels_entry.insert(0, "1")
        pixels_entry.pack(pady=5)

        tk.Label(scale_win, text="Distance in (real units):").pack(pady=5)
        real_entry = tk.Entry(scale_win)
        if not initial:
            real_entry.insert(0, f"{self.length_scale_factor:g}")
        real_entry.pack(pady=5)

        tk.Label(scale_win, text="Unit of length (e.g., mm, cm):").pack(pady=5)
        unit_entry = tk.Entry(scale_win)
        if not initial:
            unit_entry.insert(0, self.length_scale_unit)
        unit_entry.pack(pady=5)

        # Label to show calculated scale
        result_label = tk.Label(scale_win, text="Result: (waiting for input...)")
        result_label.pack(pady=10)

        # Separator line
        tk.Frame(scale_win, height=1, bg="gray").pack(fill="x", padx=20, pady=5)

        # 3D analysis checkbox (optional, slower)
        enable_3d_var = tk.BooleanVar(
            value=getattr(self, "enable_3d_analysis", False)
        )
        tk.Checkbutton(
            scale_win,
            text="-> Add path tortuosity to Pareto (3D, slower)",
            variable=enable_3d_var,
        ).pack(pady=5)

        # Region classification controls (2D sampling). Classification is
        # optional so the Pareto report can omit these columns.
        run_classification_var = tk.BooleanVar(
            value=getattr(self, "run_classification", True)
        )
        tk.Checkbutton(
            scale_win,
            text="-> Run region classification (adds report columns)",
            variable=run_classification_var,
        ).pack(pady=5)

        tk.Label(
            scale_win, text="Classification samples (default 5000):"
        ).pack(pady=5)
        samples_entry = tk.Entry(scale_win)
        samples_entry.insert(0, str(self.n_samples))
        samples_entry.pack(pady=5)

        tk.Label(scale_win, text="Region factor (default 0.5):").pack(pady=5)
        region_entry = tk.Entry(scale_win)
        region_entry.insert(0, str(self.region_factor))
        region_entry.pack(pady=5)

        def update_result(*args):
            """Update live result when values change."""
            try:
                pixels = float(pixels_entry.get())
                real_dist = float(real_entry.get())
                if pixels > 0 and real_dist > 0:
                    scale = real_dist / pixels
                    result_label.config(
                        text=f"Result: 1 pixel = {scale:.4f} {unit_entry.get().strip()}"
                    )
                else:
                    result_label.config(text="Result: invalid numbers")
            except ValueError:
                result_label.config(text="Result: waiting for valid input...")

        # Bind events so that division updates live
        pixels_entry.bind("<KeyRelease>", update_result)
        real_entry.bind("<KeyRelease>", update_result)
        unit_entry.bind("<KeyRelease>", update_result)
        update_result()

        def submit_scale():
            try:
                pixels = float(pixels_entry.get())
                real_dist = float(real_entry.get())
                unit = unit_entry.get().strip()
                n_samples = int(float(samples_entry.get()))
                region_factor = float(region_entry.get())

                if pixels <= 0 or real_dist <= 0 or unit == "":
                    raise ValueError("Invalid values provided.")
                if (
                    n_samples <= 0
                    or region_factor <= 0
                    or region_factor > 1
                ):
                    raise ValueError("Invalid sampling values provided.")

                # Store scale factors as instance variables (for immediate use)
                self.length_scale_factor = real_dist / pixels
                self.length_scale_unit = unit

                # Store in config module for analysis workflow
                config.length_scale_factor = self.length_scale_factor
                config.length_scale_unit = self.length_scale_unit

                # Store 3D analysis preference
                self.enable_3d_analysis = enable_3d_var.get()
                config.enable_3d_analysis = self.enable_3d_analysis

                # Store region-classification settings
                self.n_samples = n_samples
                self.region_factor = region_factor
                self.run_classification = run_classification_var.get()

                # Keep the main Analyze window controls in sync with this
                # settings dialog.
                if hasattr(self, "n_samples_var"):
                    self.n_samples_var.set(str(self.n_samples))
                    self.region_factor_var.set(
                        f"{self.region_factor:g}"
                    )
                    self.run_classification_var.set(
                        self.run_classification
                    )
                    self.enable_3d_var.set(
                        self.enable_3d_analysis
                    )
                    self._sync_options()

                messagebox.showinfo(
                    "Settings updated" if not initial else "Scale set",
                    f"1 pixel = {self.length_scale_factor:.4f} {self.length_scale_unit}",
                )
                scale_win.destroy()

            except ValueError:
                messagebox.showerror(
                    "Error",
                    "Please enter positive numeric values for both distances, "
                    "a non-empty unit, a positive sample count, and a positive "
                    "region factor.",
                )

        def cancel_scale():
            """Cancel the dialog."""
            if initial:
                # Startup cancel: restore the documented defaults.
                self.length_scale_factor = 1.0
                self.length_scale_unit = "px"
                self.enable_3d_analysis = False
                self.n_samples = 5000
                self.region_factor = 0.5
                self.run_classification = True

                # Store in config module
                config.length_scale_factor = 1.0
                config.length_scale_unit = "px"
                config.enable_3d_analysis = False

            scale_win.destroy()

        # Button frame for OK and Cancel
        button_frame = tk.Frame(scale_win)
        button_frame.pack(pady=10)

        submit_btn = tk.Button(button_frame, text="OK", command=submit_scale, width=10)
        submit_btn.pack(side=tk.LEFT, padx=5)

        cancel_btn = tk.Button(
            button_frame, text="Cancel", command=cancel_scale, width=10
        )
        cancel_btn.pack(side=tk.LEFT, padx=5)

        # Center popup and block main window until closed
        self.base.wait_window(scale_win)

    def _create_loading_window(self):
        """Create the progress window used during analysis."""
        self.loading_win = tk.Toplevel(self.base)
        self.loading_win.title("Analyzing...")
        self.loading_win.geometry("460x210")
        self.loading_win.transient(self.base)
        self.loading_win.resizable(False, False)
        self.loading_win.protocol("WM_DELETE_WINDOW", self._close_loading_window)

        self.loading_file_label = tk.Label(
            self.loading_win,
            text="Preparing analysis...",
            anchor="w",
            justify="left",
            wraplength=430,
        )
        self.loading_file_label.pack(fill="x", padx=15, pady=(15, 5))

        self.loading_detail_label = tk.Label(
            self.loading_win,
            text="",
            anchor="w",
            justify="left",
            wraplength=430,
        )
        self.loading_detail_label.pack(fill="x", padx=15, pady=5)

        self.loading_bar = ttk.Progressbar(
            self.loading_win,
            orient="horizontal",
            mode="determinate",
            maximum=100,
            length=430,
        )
        self.loading_bar.pack(fill="x", padx=15, pady=5)

        self.loading_pct_label = tk.Label(self.loading_win, text="0%")
        self.loading_pct_label.pack(pady=(0, 10))

        self.loading_win.update_idletasks()
        self.loading_win.lift()

    def _start_file_progress(self, plant_number, total_plants, filename):
        """Reset the progress window for the next input file."""
        if not hasattr(self, "loading_win") or not self.loading_win.winfo_exists():
            self._create_loading_window()

        if total_plants > 1:
            text = f"Plant {plant_number} of {total_plants}: {filename}"
        else:
            text = f"Analyzing: {filename}"

        self.loading_file_label.config(text=text)
        self.loading_detail_label.config(text="Computing Pareto front...")
        self.loading_bar.stop()
        self.loading_bar.config(mode="determinate")
        self.loading_bar["value"] = 0
        self.loading_pct_label.config(text="0%")
        self.loading_win.update_idletasks()

    def _update_sampling_progress(self, done, total, n_inside):
        """Update the progress bar during semi-random tree generation."""
        if not hasattr(self, "loading_win") or not self.loading_win.winfo_exists():
            return

        pct = int(round(100 * done / total)) if total else 100
        self.loading_detail_label.config(
            text=(
                f"Semi-random trees: {done}/{total} "
                f"— inside region: {n_inside}"
            )
        )

        self.loading_bar["value"] = pct
        self.loading_pct_label.config(text=f"{pct}%")

        self.loading_win.update_idletasks()

    def _finish_file_progress(self):
        """Mark the current file's progress as complete."""
        if not hasattr(self, "loading_win") or not self.loading_win.winfo_exists():
            return
        self.loading_detail_label.config(text="Saving outputs...")
        self.loading_bar["value"] = 100
        self.loading_pct_label.config(text="100%")
        self.loading_win.update_idletasks()

    def _close_loading_window(self):
        """Close the progress window if it exists."""
        if hasattr(self, "loading_win") and self.loading_win.winfo_exists():
            self.loading_win.destroy()

    def _loading_alive(self):
        """Return True while the progress window exists."""
        return (
            hasattr(self, "loading_win")
            and self.loading_win.winfo_exists()
        )

    def _drain_progress_queue(self, progress_queue):
        """Apply queued sampling progress updates on the Tk main thread."""
        while True:
            try:
                done, total, n_inside = progress_queue.get_nowait()
            except Empty:
                break
            self._update_sampling_progress(done, total, n_inside)

    def _run_in_background(
        self,
        func,
        *args,
        phase_label=None,
        indeterminate=False,
        uses_progress=False,
        **kwargs,
    ):
        """Run a CPU-heavy analysis function without blocking Tk.

        The worker thread must not touch Tk widgets. Progress callbacks are
        placed on a queue and applied by the main thread while it pumps events.
        """
        if self._loading_alive():
            if phase_label is not None:
                self.loading_detail_label.config(text=phase_label)
            if indeterminate:
                self.loading_bar.stop()
                self.loading_bar.config(mode="indeterminate")
                self.loading_bar.start(15)
            else:
                self.loading_bar.stop()
                self.loading_bar.config(mode="determinate")
                self.loading_bar["value"] = 0
                self.loading_pct_label.config(text="0%")
            self.loading_win.update_idletasks()

        result = {}
        error = {}
        progress_queue = Queue()

        def worker():
            call_kwargs = dict(kwargs)
            if uses_progress:
                call_kwargs["progress_callback"] = (
                    lambda *values: progress_queue.put(values)
                )
            try:
                result["value"] = func(*args, **call_kwargs)
            except Exception as exc:  # re-raised on the Tk thread
                error["value"] = exc

        # Tk objects must only be finalized on the Tk main thread. The worker
        # allocates heavily, which can trigger Python's cyclic GC there and
        # finalize unreachable Tk images/variables from the GUI thread. Freeze
        # the existing object graph while the worker runs, then unfreeze and
        # collect on the main thread after the worker has finished.
        gc.collect()
        gc.freeze()
        thread = None
        try:
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            while thread.is_alive():
                self._drain_progress_queue(progress_queue)
                self.base.update()
                time.sleep(0.05)

            self._drain_progress_queue(progress_queue)
            self.base.update()
        finally:
            if thread is not None and thread.is_alive():
                thread.join()
            gc.unfreeze()
            gc.collect()

        if self._loading_alive():
            if indeterminate:
                self.loading_bar.stop()
                self.loading_bar.config(mode="determinate")
            self.loading_win.update_idletasks()

        if "value" in error:
            raise error["value"]
        return result.get("value")

    def import_file(self):
        """Load input files."""
        self.tree_paths = filedialog.askopenfilenames(
            parent=self.base, initialdir="./", title="Select files to analyze:"
        )

        if len(self.tree_paths) == 0:  # no selection made
            return

        # Inform user about next step
        messagebox.showinfo(
            "Select Output Folder",
            f"Selected {len(self.tree_paths)} file(s) for analysis.\n\n"
            "Next: Choose where to save the results (CSV reports and plots).",
        )

        # Get output folder
        output_folder = filedialog.askdirectory(
            parent=self.base,
            initialdir="./",
            title="Select output folder for analysis results (CSV & plots):",
            mustexist=True,
        )

        # Check if user cancelled
        if not output_folder:
            messagebox.showwarning(
                "Cancelled", "No output folder selected. Analysis cancelled."
            )
            return

        self.output_path = Path(output_folder)

        # create the CSV reports
        timestamp = datetime.now()
        stamp = timestamp.strftime("%Y%m%d_%H%M%S")
        report_rsa_dest = self.output_path / f"report_rsa_{stamp}.csv"
        report_pareto_dest = self.output_path / f"report_pareto_{stamp}.csv"
        report_3d_dest = self.output_path / f"report_3d_{stamp}.csv"

        # Disable buttons during analysis to prevent re-clicks and rendering issues
        self.load_button.config(state="disabled")
        self.settings_button.config(state="disabled")

        # Show analyzing status immediately
        self.output_info = f"Analyzing {len(self.tree_paths)} file(s)..."
        self.output.config(text=self.output_info)
        self.output.update_idletasks()  # Force label refresh only
        i = 1

        for json_file in self.tree_paths:
            graph_name = Path(json_file).name
            graph_name_noext = Path(graph_name).stem
            pareto_name = graph_name_noext + "_pareto.png"
            pareto_3d_name = graph_name_noext + "_pareto_3d.png"
            sampling_name = graph_name_noext + "_sampling.html"

            pareto_path = self.output_path / pareto_name
            pareto_3d_path = self.output_path / pareto_3d_name
            sampling_path = self.output_path / sampling_name

            # update current file count list
            self.output_info = self.output_info + "\n" + graph_name
            self.output.config(text=self.output_info)
            self.output.update_idletasks()  # Force label refresh only

            # load and process graph data
            with open(json_file, mode="r") as h:
                data = json.load(h)

                # Validate JSON format - must be networkx adjacency format
                if (
                    not isinstance(data, dict)
                    or "nodes" not in data
                    or "adjacency" not in data
                ):
                    error_msg = (
                        f"Invalid JSON format in {graph_name}\n\n"
                        "Expected networkx adjacency format with 'nodes' and 'adjacency' keys.\n"
                        "This file appears to be in a different format (possibly a tree/node format).\n\n"
                        "Only JSON files exported from the Ariadne tracer can be analyzed.\n"
                        "Test fixture files (test_*.json) are for unit testing only."
                    )
                    messagebox.showerror("Invalid File Format", error_msg)
                    self._close_loading_window()
                    self.load_button.config(state="normal")
                    self.settings_button.config(state="normal")
                    return

                graph = json_graph.adjacency_graph(data)

            self._start_file_progress(i, len(self.tree_paths), graph_name)

            # Compact tree geometries for the interactive HTML hover panel.
            hover_trees = {}

            # perform analysis in the background so Tk stays responsive
            try:
                results, front, randoms, results_3d, front_3d, randoms_3d = (
                    self._run_in_background(
                        analyze,
                        graph,
                        enable_3d=config.enable_3d_analysis,
                        n_random=500,
                        tree_payloads=hover_trees,
                        phase_label="Computing Pareto front...",
                        indeterminate=True,
                    )
                )
            except Exception:
                logging.exception("Analysis failed for %s", graph_name)
                messagebox.showerror(
                    "Analysis failed",
                    f"Could not analyze {graph_name}.\n\n"
                    "See the console/log for details.",
                )
                self._close_loading_window()
                self.load_button.config(state="normal")
                self.settings_button.config(state="normal")
                return

            # Local region classification (2D only). Reuses the front and the
            # straightened-tree reference already computed by analyze().
            # It is optional so the Pareto report can omit these six columns.
            if getattr(self, "run_classification", True):
                try:
                    sampling_results = self._run_in_background(
                        quantify.classify_region,
                        graph.to_undirected(),
                        front,
                        [results["Total root length"], results["Travel distance"]],
                        n_samples=self.n_samples,
                        region_factor=self.region_factor,
                        save_html_path=sampling_path,
                        scale_factor=self.length_scale_factor,
                        unit=self.length_scale_unit,
                        verbose=False,
                        phase_label="Generating semi-random trees...",
                        indeterminate=False,
                        uses_progress=True,
                    )
                except Exception:
                    logging.exception(
                        "Region classification failed for %s", graph_name
                    )
                    sampling_results = {
                        field: None
                        for field in quantify.REGION_CLASSIFICATION_FIELDS
                    }
                results.update(sampling_results)

            # Split digitized RSA measurements from Pareto/straightened results.
            rsa_results, pareto_results = split_analysis_results(results)
            rsa_results["filename"] = graph_name_noext
            pareto_results["filename"] = graph_name_noext
            if config.enable_3d_analysis:
                results_3d["filename"] = graph_name_noext

            scaled_rsa_results = scaling.apply_scaling_transformation(
                rsa_results, self.length_scale_factor
            )
            scaled_pareto_results = scaling.apply_scaling_transformation(
                pareto_results, self.length_scale_factor
            )

            # Write the digitized-RSA report.
            with open(
                report_rsa_dest, "a", encoding="utf-8", newline=""
            ) as csvfile:
                w = csv.DictWriter(csvfile, fieldnames=scaled_rsa_results.keys())
                if i == 1:  # Write header only for the first file
                    w.writeheader()
                w.writerow(scaled_rsa_results)

            # Write the Pareto-analysis report.
            with open(
                report_pareto_dest, "a", encoding="utf-8", newline=""
            ) as csvfile:
                w = csv.DictWriter(
                    csvfile, fieldnames=scaled_pareto_results.keys()
                )
                if i == 1:
                    w.writeheader()
                w.writerow(scaled_pareto_results)

            # Write the optional 3D Pareto report.
            if config.enable_3d_analysis:
                scaled_results_3d = scaling.apply_scaling_transformation(
                    results_3d, self.length_scale_factor
                )
                with open(
                    report_3d_dest, "a", encoding="utf-8", newline=""
                ) as csvfile:
                    w = csv.DictWriter(
                        csvfile, fieldnames=scaled_results_3d.keys()
                    )
                    if i == 1:
                        w.writeheader()
                    w.writerow(scaled_results_3d)

            # debug
            logging.debug(f"PR length: {results['PR length']}")
            logging.debug(f"Tortuosity: {results['Tortuosity']}")
            logging.debug(f"Total root length: {results['Total root length']}")
            logging.debug(
                f"Average travel distance: {results['Travel distance']}"
            )
            logging.debug(
                f"Total root length (random): {results['Total root length (random)']}"
            )
            logging.debug(
                f"Average travel distance (random): {results['Travel distance (random)']}"
            )

            self._finish_file_progress()

            # make pareto plot and save
            quantify.plot_all(
                front,
                [results["Total root length"], results["Travel distance"]],
                randoms,
                results["Total root length (random)"],
                results["Travel distance (random)"],
                pareto_path,
                hover_trees=hover_trees,
            )

            # make 3D pareto plot and save (only when enabled)
            if config.enable_3d_analysis:
                quantify.plot_all_3d(
                    front_3d,
                    [
                        results_3d["Total root length"],
                        results_3d["Travel distance"],
                        results_3d["Path tortuosity"],
                    ],
                    randoms_3d,
                    results_3d["Total root length (random)"],
                    results_3d["Travel distance (random)"],
                    results_3d["Path tortuosity (random)"],
                    pareto_3d_path,
                )

            print(f"Processed file {i}/{len(self.tree_paths)}")
            i += 1

        # Close the progress window and re-enable buttons
        self._close_loading_window()
        self.load_button.config(state="normal")
        self.settings_button.config(state="normal")

        # show confirmation message
        print("Finished.")

        # Show completion dialog with output locations
        csv_report_lines = (
            f"  • RSA measurements CSV: {report_rsa_dest.name}\n"
            f"  • Pareto analysis CSV: {report_pareto_dest.name}\n"
        )
        if config.enable_3d_analysis:
            csv_report_lines += f"  • 3D Pareto CSV: {report_3d_dest.name}\n"

        completion_msg = (
            f"Analysis Complete!\n\n"
            f"Processed {len(self.tree_paths)} file(s)\n\n"
            f"Output folder: {self.output_path}\n\n"
            f"Generated files:\n"
            f"{csv_report_lines}"
            f"  • Pareto plots: {len(self.tree_paths)} set(s) of PNG/SVG/HTML\n"
            f"  • Sampling plots: {len(self.tree_paths)} HTML file(s)\n"
            f"  • Interactive plots use the shared plotly.min.js in this folder\n\n"
            f"You can now open the output folder to view results."
        )
        messagebox.showinfo("Analysis Complete", completion_msg)

    def clear(self):
        """Clean up a previously imported file."""
        # take care of self.path, self.results, buttons, etc
        pass


def main():
    base = tk.Tk()
    base.title("Ariadne")
    StartupUI(base)
    base.mainloop()


if __name__ == "__main__":
    main()
