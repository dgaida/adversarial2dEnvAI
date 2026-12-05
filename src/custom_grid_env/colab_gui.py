"""GUI for the CustomGrid environment in Google Colab."""

import html
import os
import time
import threading
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
from sklearn.neighbors import KernelDensity
from typing import Type, List, Tuple
from .interface import AgentInterface
from .logger import get_logger

from .agents.adversarial_agents import AdversarialAgent, ExpectimaxAgent, MinimaxAgent
from .agents.base_agent import Agent
from .agents.chase_ghost_agent import ChaseGhostAgent
from .agents.q_learning_agent import QLearningAgent
from .agents.random_ghost_agent import RandomGhostAgent
from .agents.random_player_agent import RandomPlayerAgent
from .agents.value_iteration_agent import ValueIterationAgent
from .planner import API_KEY_GUIDE_URL, DEFAULT_API_CHOICE, DEFAULT_LLM, TaskPlanner

logger = get_logger(__name__)

# Set dummy video driver for headless environment (Colab)
os.environ["SDL_VIDEODRIVER"] = "dummy"


class ColabGUI:
    """A GUI for the CustomGrid environment that runs in Google Colab."""

    def __init__(
        self,
        agent_class: Type[Agent] = RandomPlayerAgent,
        slip_probability: float = 0.1,
        api_choice: str = DEFAULT_API_CHOICE,
        llm: str = DEFAULT_LLM,
    ):
        """Initializes the ColabGUI.

        Args:
            agent_class (Type[Agent]): The agent class to use for the agent.
            slip_probability (float): Probability of slipping.
            api_choice (str): LLM provider for task planning, e.g. ``"kiconnect"``
                (default), ``"groq"``, ``"openai"`` or ``"gemini"``.
            llm (str): Model name as listed by that provider, e.g.
                ``"openai-gpt5.5"`` (default).
        """
        self.interface = AgentInterface(
            render=True,
            render_mode="rgb_array",
            slip_probability=slip_probability,
            use_particle_filter=True,
        )
        self.interface.render_enabled = False
        self.agent = agent_class(
            self.interface.get_action_space(), env=self.interface.env
        )
        self.obs = self.interface.reset()
        self.planner = TaskPlanner(self.interface.env, api_choice=api_choice, llm=llm)

        # Planning & Execution State
        self.lock = threading.RLock()
        self.planned_targets: List[Tuple[int, int]] = []
        self.visited_mask: List[bool] = []
        self.executing = False
        self.paused = False

        # Output Widgets
        self.output = widgets.Output()
        self.llm_output_area = widgets.Textarea(
            value="",
            placeholder="LLM Response will appear here...",
            description="LLM Answer:",
            disabled=True,
            layout=widgets.Layout(width="100%", height="100px"),
        )
        self.llm_status_label = widgets.HTML(value=self._llm_status_html())
        self.target_status_area = widgets.VBox(
            [widgets.Label(value="No plan yet.")],
            layout=widgets.Layout(border="1px solid gray", padding="5px", width="100%"),
        )

        # Action Buttons
        self.next_button = widgets.Button(
            description="Next Step", button_style="primary"
        )
        self.reset_button = widgets.Button(
            description="Reset Episode", button_style="warning"
        )
        self.plan_button = widgets.Button(description="Plan", button_style="info")
        self.execute_button = widgets.Button(
            description="Execute", button_style="success"
        )
        self.pause_button = widgets.Button(description="Pause", button_style="danger")

        # Configuration Widgets
        self.pf_toggle = widgets.Checkbox(value=True, description="Show Particles")
        self.deterministic_toggle = widgets.Checkbox(
            value=False, description="Deterministic (Movement only)"
        )
        self.use_ghost_toggle = widgets.Checkbox(value=True, description="Use Ghost")

        self.sensor_dropdown = widgets.Dropdown(
            options=[
                ("Neural Net", "cnn"),
                ("Color Sensor", "color"),
                ("Both", "both"),
            ],
            value="both",
            description="PF Sensors:",
        )
        self.slip_type_dropdown = widgets.Dropdown(
            options=[
                ("Perpendicular", "perpendicular"),
                ("Longitudinal", "longitudinal"),
            ],
            value="longitudinal",
            description="Slip Type:",
        )
        self.agent_dropdown = widgets.Dropdown(
            options=[
                ("Minimax", "minimax"),
                ("Expectimax", "expectimax"),
                ("Value Iteration", "value_iteration"),
                ("Q-Learning", "q_learning"),
                ("Random", "random"),
            ],
            value=(
                "random"
                if agent_class == RandomPlayerAgent
                else (
                    "minimax"
                    if agent_class == MinimaxAgent
                    else (
                        "expectimax"
                        if agent_class == ExpectimaxAgent
                        else (
                            "value_iteration"
                            if agent_class == ValueIterationAgent
                            else "q_learning"
                        )
                    )
                )
            ),
            description="Agent Type:",
        )
        self.ghost_dropdown = widgets.Dropdown(
            options=[
                ("Chase Agent", "chase"),
                ("Random", "random"),
                ("Minimax", "minimax"),
            ],
            value="chase",
            description="Ghost Type:",
        )
        self.knowledge_dropdown = widgets.Dropdown(
            options=[
                ("Actual State", "actual"),
                ("Estimated State", "estimated"),
            ],
            value="actual",
            description="Agent Knowledge:",
        )
        self.color_quality_dropdown = widgets.Dropdown(
            options=[
                ("100%", 1.0),
                ("90%", 0.9),
                ("80%", 0.8),
                ("70%", 0.7),
            ],
            value=0.8,
            description="Color Acc:",
        )
        self.stats_label = widgets.Label(value="Steps: 0 | Total Reward: 0.0")

        self.task_input = widgets.Textarea(
            value=(
                "Besuche in optimaler Reihenfolge die folgenden drei Felder und kehre zum Ausgangsort zurück:\n"
                "- das Feld in dem man Klaviermusik hört, \n"
                "- das Feld wo man das Bild des Hundes sieht und Rockmusik hört \n"
                "- das Feld mit dem Schriftzug 'Ziel'"
            ),
            placeholder="Task description",
            description="Task:",
            layout=widgets.Layout(width="100%", height="100px"),
        )

        # Layout Grouping
        ghost_box = widgets.VBox(
            [
                widgets.HTML("<b>Ghost Settings</b>"),
                self.use_ghost_toggle,
                self.ghost_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )
        pf_uncertainty_box = widgets.VBox(
            [
                widgets.HTML("<b>Uncertainty & PF</b>"),
                self.deterministic_toggle,
                self.slip_type_dropdown,
                self.pf_toggle,
                self.sensor_dropdown,
                self.color_quality_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )
        agent_box = widgets.VBox(
            [
                widgets.HTML("<b>Agent Settings</b>"),
                self.agent_dropdown,
                self.knowledge_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )

        self.controls = widgets.VBox(
            [
                widgets.HBox([self.next_button, self.reset_button, self.stats_label]),
                widgets.HBox([agent_box, ghost_box, pf_uncertainty_box]),
                widgets.VBox(
                    [
                        widgets.HTML("<b>Task Planning</b>"),
                        self.llm_status_label,
                        self.task_input,
                        widgets.HBox(
                            [self.plan_button, self.execute_button, self.pause_button]
                        ),
                        self.llm_output_area,
                        widgets.HTML("<b>Planned Targets</b>"),
                        self.target_status_area,
                    ],
                    layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
                ),
            ]
        )

        # Event handlers
        self.next_button.on_click(self._on_next_click)
        self.reset_button.on_click(self._on_reset_click)
        self.plan_button.on_click(self._on_plan_click)
        self.execute_button.on_click(self._on_execute_click)
        self.pause_button.on_click(self._on_pause_click)
        self.pf_toggle.observe(self._on_pf_toggle_change, names="value")
        self.deterministic_toggle.observe(self._on_deterministic_change, names="value")
        self.use_ghost_toggle.observe(self._on_use_ghost_change, names="value")
        self.sensor_dropdown.observe(self._on_sensor_change, names="value")
        self.slip_type_dropdown.observe(self._on_slip_type_change, names="value")
        self.agent_dropdown.observe(self._on_agent_change, names="value")
        self.ghost_dropdown.observe(self._on_ghost_change, names="value")
        self.color_quality_dropdown.observe(
            self._on_color_quality_change, names="value"
        )
        self.knowledge_dropdown.observe(self._on_knowledge_change, names="value")

    def _llm_status_html(self) -> str:
        """Builds the status line that names the LLM used for task planning.

        Returns:
            str: HTML snippet with the provider and model, or the reason why no
                LLM is available.
        """
        if self.planner.llm_client is not None:
            return f"LLM: <code>{html.escape(self.planner.llm_description)}</code>"
        reason = html.escape(self.planner.llm_error or "unknown error")
        link = f"<a href='{API_KEY_GUIDE_URL}' target='_blank'>{API_KEY_GUIDE_URL}</a>"
        reason = reason.replace(API_KEY_GUIDE_URL, link)
        return f"<span style='color: #b00020'>LLM not available: {reason}</span>"

    def _on_knowledge_change(self, change):
        """Callback for the agent knowledge dropdown."""
        self._update_display()

    def _on_deterministic_change(self, change):
        """Callback for the deterministic toggle."""
        self.interface.env.deterministic = change["new"]
        self._update_display()

    def _on_use_ghost_change(self, change):
        """Callback for the use ghost toggle."""
        self.interface.env.use_ghost = change["new"]
        self._update_display()

    def _on_plan_click(self, b):
        """Callback for the 'Plan' button."""
        # Drop the previous plan so that 'Execute' never runs an outdated one.
        self.planned_targets = []
        self.visited_mask = []
        self.target_status_area.children = [widgets.Label(value="Planning...")]
        self.llm_output_area.value = "Planning... please wait."

        # Identify targets using LLM; block further clicks while it runs.
        self.plan_button.disabled = True
        try:
            targets, response = self.planner.identify_targets(self.task_input.value)
        finally:
            self.plan_button.disabled = False
        self.llm_output_area.value = response

        if not targets:
            self.target_status_area.children = [
                widgets.Label(value="No targets identified. See the LLM answer above.")
            ]
            return

        # Solve TSP
        ordered_targets = self.planner.solve_tsp(
            tuple(self.interface.env.agent_pos), targets
        )

        # Full targets: ordered targets + return to start
        self.planned_targets = ordered_targets + [tuple(self.interface.env.start_pos)]
        self.visited_mask = [False] * len(self.planned_targets)

        self._update_target_status()
        self._update_display()

    def _update_target_status(self):
        """Updates the target status visualization."""
        labels = []
        for i, target in enumerate(self.planned_targets):
            status = "✅" if self.visited_mask[i] else "⭕"
            name = "Start" if i == len(self.planned_targets) - 1 else f"Target {i+1}"
            labels.append(widgets.Label(value=f"{status} {name}: {target}"))
        self.target_status_area.children = labels

    def _on_execute_click_threaded(self, b):
        """Callback for the 'Execute' button (threaded version)."""
        if not self.planned_targets:
            return

        if self.executing:
            return

        self.executing = True
        self.paused = False
        self.pause_button.description = "Pause"

        # Run execution loop in a separate thread
        threading.Thread(target=self._run_execution, daemon=True).start()

    def _on_execute_click(self, b):
        """Callback for the 'Execute' button."""
        if not hasattr(self, "planned_targets") or not self.planned_targets:
            # For PFColabGUI, we might not have planned_targets
            self.executing = True
            self.paused = False
            self.pause_button.description = "Pause"
            self._run_execution()
            return

        if self.executing:
            return

        self.executing = True
        self.paused = False
        self.pause_button.description = "Pause"

        # Synchronous execution to avoid Matplotlib threading issues
        self._run_execution()

    def _on_pause_click(self, b):
        """Callback for the 'Pause' button."""
        self.paused = not self.paused
        self.pause_button.description = "Resume" if self.paused else "Pause"

    def _run_execution(self):
        """Runs the execution loop."""
        try:
            for i, target in enumerate(self.planned_targets):
                if self.visited_mask[i]:
                    continue

                # Auto-train Q-learning if agent has no knowledge of the target
                if isinstance(self.agent, QLearningAgent):
                    self._train_q_learning(target)

                # Use current agent for execution
                self.interface.env.set_goal(target)
                self.interface.terminated = False
                self.interface.truncated = False

                # While the agent is not at the target, keep taking steps
                while True:
                    if not self.executing:
                        return

                    while self.paused:
                        time.sleep(0.1)
                        if not self.executing:
                            return

                    # Check if current position (estimated or actual) reached target
                    if (
                        self.knowledge_dropdown.value == "estimated"
                        and self.interface.pf
                    ):
                        curr_pos = tuple(
                            self.interface.pf.get_estimated_position()["cell_pos"]
                        )
                    else:
                        curr_pos = tuple(self.interface.env.agent_pos)

                    logger.debug(f"Target: {target}, Current Pos: {curr_pos}")
                    if curr_pos == target:
                        break

                    # Perform one step using current agent settings
                    self._on_next_click(None)
                    time.sleep(0.5)  # Delay for visualization in Colab

                    if self.interface.is_terminated():
                        stats = self.interface.get_episode_stats()
                        if stats.get("caught_by_ghost"):
                            logger.info("Execution loop interrupted: caught by ghost.")
                            return
                        # If goal reached but not the final target, keep going
                        break

                self.visited_mask[i] = True
                logger.info(f"Target {i+1} reached: {target}")
                self._update_target_status()
        finally:
            self.executing = False

    def _on_next_click(self, b):
        """Callback for the 'Next Step' button."""
        if self.interface.is_terminated():
            logger.info(
                "Execution loop interrupted: environment terminated (caught by ghost?)."
            )
        if self.interface.is_terminated():
            return

        if self.knowledge_dropdown.value == "estimated" and self.interface.pf:
            est_pos = self.interface.pf.get_estimated_position()["cell_pos"]
            self.agent.perceived_agent_pos = est_pos
            # Ghost position is also relative to estimated agent position in observation
            # but for adversarial agents we need the absolute ghost position.
            # We assume the agent knows where the ghost is relative to its estimate.
            actual_agent_pos = self.interface.env.agent_pos
            actual_ghost_pos = self.interface.env.ghost_pos
            rel_ghost = [
                actual_ghost_pos[0] - actual_agent_pos[0],
                actual_ghost_pos[1] - actual_agent_pos[1],
            ]
            self.agent.perceived_ghost_pos = [
                est_pos[0] + rel_ghost[0],
                est_pos[1] + rel_ghost[1],
            ]
        else:
            self.agent.perceived_agent_pos = None
            self.agent.perceived_ghost_pos = None

        # Store old state for Q-learning update
        if self.agent.perceived_agent_pos is not None:
            state = tuple(self.agent.perceived_agent_pos)
        else:
            state = tuple(self.interface.env.agent_pos)

        action = self.agent.get_action(self.obs)
        self.obs, reward, done, info = self.interface.step(action)

        # Update Q-learning agent if applicable
        if isinstance(self.agent, QLearningAgent):
            if self.agent.perceived_agent_pos is not None:
                next_state = tuple(self.agent.perceived_agent_pos)
            else:
                next_state = tuple(self.interface.env.agent_pos)
            self.agent.update(state, action, reward, next_state, done)

        self._update_display()

    def _train_q_learning(self, target: Tuple[int, int], episodes: int = 200):
        """Trains the Q-Learning agent for a specific target."""
        if not isinstance(self.agent, QLearningAgent):
            return

        with self.output:
            print(f"Training Q-Learning agent for target {target}...")
            progress = widgets.IntProgress(
                value=0,
                min=0,
                max=episodes,
                description="Training:",
                layout=widgets.Layout(width="100%"),
            )
            display(progress)

            # Backup current env state
            original_goal = None
            for r in range(self.interface.env.rows):
                for c in range(self.interface.env.cols):
                    if self.interface.env.grid[r, c]["is_goal"]:
                        original_goal = (r, c)
                        break

            # Set training goal
            self.interface.env.set_goal(target)

            # Training loop
            for ep in range(episodes):
                self.interface.reset()
                state = tuple(self.interface.env.agent_pos)
                done = False
                while not done:
                    # Use epsilon-greedy from agent
                    action = self.agent.get_action({"agent_pos": state})
                    obs, reward, done, info = self.interface.step(action)
                    next_state = tuple(self.interface.env.agent_pos)
                    self.agent.update(state, action, reward, next_state, done)
                    state = next_state

                progress.value = ep + 1

            # Restore goal
            if original_goal:
                self.interface.env.set_goal(original_goal)

            clear_output(wait=True)
            print(f"Training for target {target} complete!")
            time.sleep(1)
            self._update_display()

    def _on_reset_click(self, b):
        """Callback for the 'Reset Episode' button."""
        self.executing = False
        self.obs = self.interface.reset()
        if hasattr(self, "planned_targets"):
            self.planned_targets = []
            self.visited_mask = []
            self.target_status_area.children = [widgets.Label(value="No plan yet.")]
        self._update_display()

    def _on_pf_toggle_change(self, change):
        """Callback for the particle filter toggle."""
        self.interface.show_particles = change["new"]
        self._update_display()

    def _on_sensor_change(self, change):
        """Callback for the sensor selection dropdown."""
        self.interface.pf_sensor_mode = change["new"]
        self._update_display()

    def _on_slip_type_change(self, change):
        """Callback for the slip type dropdown."""
        self.interface.env.slip_type = change["new"]
        self._update_display()

    def _on_agent_change(self, change):
        """Callback for the agent behavior dropdown."""
        if change["new"] == "minimax":
            self.agent = MinimaxAgent(
                self.interface.get_action_space(), env=self.interface.env
            )
        elif change["new"] == "expectimax":
            self.agent = ExpectimaxAgent(
                self.interface.get_action_space(), env=self.interface.env
            )
        elif change["new"] == "value_iteration":
            self.agent = ValueIterationAgent(
                self.interface.get_action_space(), env=self.interface.env
            )
        elif change["new"] == "q_learning":
            self.agent = QLearningAgent(
                self.interface.get_action_space(), env=self.interface.env
            )
        else:
            self.agent = RandomPlayerAgent(
                self.interface.get_action_space(), env=self.interface.env
            )
        self._update_display()

    def _on_color_quality_change(self, change):
        """Callback for the color quality dropdown."""
        self.interface.env.color_sensor_quality = change["new"]
        self._update_display()

    def _on_ghost_change(self, change):
        """Callback for the ghost behavior dropdown."""
        if change["new"] == "chase":
            self.interface.set_ghost_agent(ChaseGhostAgent)
        elif change["new"] == "minimax":
            self.interface.set_ghost_agent(MinimaxAgent)
        else:
            self.interface.set_ghost_agent(RandomGhostAgent)
        self._update_display()

    def _update_display(self):
        """Updates the display with the latest environment state and plots."""
        # Explicitly set particles in environment info for renderer
        if self.interface.pf and self.interface.show_particles:
            self.interface.env.info["particles"] = self.interface.pf.get_particles()
            self.interface.env.info["show_particles"] = True
        else:
            self.interface.env.info.pop("show_particles", None)

        # Precompute minimax/expectimax/Q-values if applicable
        agent_values = None
        ghost_values = None
        q_values = None

        if isinstance(
            self.agent, (AdversarialAgent, ValueIterationAgent, QLearningAgent)
        ):
            if isinstance(self.agent, QLearningAgent):
                q_values = np.zeros(
                    (
                        self.interface.env.rows,
                        self.interface.env.cols,
                        self.interface.env.action_space.n,
                    )
                )
                for r in range(self.interface.env.rows):
                    for c in range(self.interface.env.cols):
                        q_values[r, c] = self.agent._get_q_values((r, c))
            else:
                agent_values = np.zeros(
                    (self.interface.env.rows, self.interface.env.cols)
                )
                for r in range(self.interface.env.rows):
                    for c in range(self.interface.env.cols):
                        if isinstance(self.agent, AdversarialAgent):
                            agent_values[r, c] = self.agent.get_value(
                                [r, c], self.interface.env.ghost_pos
                            )
                        else:
                            agent_values[r, c] = self.agent.get_value((r, c))
        ghost_agent = self.interface._ghost_agent
        if isinstance(ghost_agent, AdversarialAgent):
            ghost_values = np.zeros((self.interface.env.rows, self.interface.env.cols))
            for r in range(self.interface.env.rows):
                for c in range(self.interface.env.cols):
                    ghost_values[r, c] = ghost_agent.get_value(
                        self.interface.env.agent_pos, [r, c]
                    )

        self.interface.env.info["agent_values"] = agent_values
        self.interface.env.info["ghost_values"] = ghost_values
        self.interface.env.info["q_values"] = q_values

        # Ensure particles are set again right before rendering to be sure
        if self.interface.pf and self.interface.show_particles:
            self.interface.env.info["particles"] = self.interface.pf.get_particles()
            self.interface.env.info["show_particles"] = True

        img = self.interface.env.render()
        logger.debug(
            f"ColabGUI: Display updated. Agent at {self.interface.env.agent_pos}"
        )

        fig = None
        if img is not None:
            # Create a figure with two subplots: Grid and Probability Distribution
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [1.2, 1]}
            )

            # Plot 1: Environment Grid
            ax1.imshow(img)
            ax1.axis("off")
            ax1.set_title("Environment Grid")

            # Plot 2: Multimodal Probability Distribution (KDE)
            if self.interface.pf:
                rows, cols = self.interface.env.rows, self.interface.env.cols
                particles = np.array(self.interface.pf.get_particles())
                weights = self.interface.pf.weights

                # Fit KDE to particles
                # Use a small bandwidth for localized distribution
                kde = KernelDensity(kernel="gaussian", bandwidth=0.3).fit(
                    particles, sample_weight=weights
                )

                # Create a fine grid for KDE evaluation
                res = 100
                x_lin = np.linspace(0, rows, res)
                y_lin = np.linspace(0, cols, res)
                Y_grid, X_grid = np.meshgrid(y_lin, x_lin)
                grid_coords = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T

                # Evaluate log-density
                log_dens = kde.score_samples(grid_coords)
                dens = np.exp(log_dens).reshape(X_grid.shape)

                # Plotting the contour plot
                im = ax2.contourf(Y_grid, X_grid, dens, levels=20, cmap="viridis")
                # Add contour lines for better visualization of the "elevation"
                ax2.contour(Y_grid, X_grid, dens, levels=10, colors="white", alpha=0.3)
                ax2.set_aspect("equal")
                ax2.set_xlim(0, cols)
                ax2.set_ylim(rows, 0)  # Inverted for grid coordinates (row 0 at top)

                # Set explicit ticks for rows and columns
                ax2.set_xticks(np.arange(0, cols))
                ax2.set_yticks(np.arange(0, rows))

                ax2.set_title("Estimated Probability Distribution (KDE)")
                ax2.set_xlabel("Column")
                ax2.set_ylabel("Row")
                ax2.grid(True, linestyle="--", alpha=0.5)
                fig.colorbar(im, ax2, label="Probability Density")

                # Draw estimated position as a small filled circle
                est_pos = self.interface.pf.get_estimated_position()
                float_pos = est_pos["float_pos"]  # [row, col]
                ax2.scatter(
                    float_pos[1],
                    float_pos[0],
                    color="red",
                    marker="X",
                    s=150,
                    edgecolors="white",
                    linewidths=2,
                    label="Estimated Position",
                    zorder=5,
                )
                ax2.legend()

            plt.tight_layout()

        stats = self.interface.get_episode_stats()
        stats_text = (
            f"Steps: {stats['steps']} | Total Reward: {stats['total_reward']:.1f}"
        )

        success_message = ""
        if stats["terminated"]:
            if stats["reached_goal"]:
                success_message = "SUCCESS: Goal reached!"
            elif stats["caught_by_ghost"]:
                success_message = "FAILURE: Caught by ghost!"

        with self.output:
            clear_output(wait=True)
            if fig is not None:
                display(fig)
                plt.close(fig)
            self.stats_label.value = stats_text
            if success_message:
                print(success_message)

    def run(self):
        """Displays the GUI and performs initial render."""
        display(self.controls, self.output)
        self._update_display()


class PFColabGUI(ColabGUI):
    """A simplified GUI for the CustomGrid environment focusing on the Particle Filter."""

    def __init__(
        self,
        agent_class: Type[Agent] = ValueIterationAgent,
        slip_probability: float = 0.1,
    ):
        """Initializes the PFColabGUI.

        Args:
            agent_class (Type[Agent]): The agent class to use for the agent.
            slip_probability (float): Probability of slipping.
        """
        # Initialize AgentInterface with use_ghost=False
        self.interface = AgentInterface(
            render=True,
            render_mode="rgb_array",
            slip_probability=slip_probability,
            use_particle_filter=True,
            use_ghost=False,
        )
        self.interface.render_enabled = False
        self.agent = agent_class(
            self.interface.get_action_space(), env=self.interface.env
        )
        self.obs = self.interface.reset()

        # State
        self.executing = False
        self.paused = False

        # Output Widgets
        self.output = widgets.Output()

        # Action Buttons
        self.next_button = widgets.Button(
            description="Next Step", button_style="primary"
        )
        self.reset_button = widgets.Button(
            description="Reset Episode", button_style="warning"
        )
        self.execute_button = widgets.Button(
            description="Execute", button_style="success"
        )
        self.pause_button = widgets.Button(description="Pause", button_style="danger")

        # PF & Uncertainty Widgets
        self.pf_toggle = widgets.Checkbox(value=True, description="Show Particles")
        self.deterministic_toggle = widgets.Checkbox(
            value=False, description="Deterministic (Movement only)"
        )
        self.sensor_dropdown = widgets.Dropdown(
            options=[
                ("Neural Net", "cnn"),
                ("Color Sensor", "color"),
                ("Both", "both"),
            ],
            value="both",
            description="PF Sensors:",
        )
        self.slip_type_dropdown = widgets.Dropdown(
            options=[
                ("Perpendicular", "perpendicular"),
                ("Longitudinal", "longitudinal"),
            ],
            value="longitudinal",
            description="Slip Type:",
        )
        self.color_quality_dropdown = widgets.Dropdown(
            options=[
                ("100%", 1.0),
                ("90%", 0.9),
                ("80%", 0.8),
                ("70%", 0.7),
            ],
            value=0.8,
            description="Color Acc:",
        )
        self.particle_count_dropdown = widgets.Dropdown(
            options=[20, 40, 100, 200],
            value=200,
            description="Particles:",
        )
        self.knowledge_dropdown = widgets.Dropdown(
            options=[
                ("Actual State", "actual"),
                ("Estimated State", "estimated"),
            ],
            value="actual",
            description="Agent Knowledge:",
        )

        # Manual Goal Widgets
        self.goal_row_input = widgets.BoundedIntText(
            value=3,
            min=0,
            max=3,
            step=1,
            description="Goal Row:",
            layout=widgets.Layout(width="150px"),
        )
        self.goal_col_input = widgets.BoundedIntText(
            value=1,
            min=0,
            max=4,
            step=1,
            description="Goal Col:",
            layout=widgets.Layout(width="150px"),
        )
        self.set_goal_button = widgets.Button(
            description="Set Goal", button_style="info"
        )

        self.stats_label = widgets.Label(value="Steps: 0 | Total Reward: 0.0")

        # Layout Grouping
        pf_uncertainty_box = widgets.VBox(
            [
                widgets.HTML("<b>Uncertainty & PF</b>"),
                self.deterministic_toggle,
                self.slip_type_dropdown,
                self.pf_toggle,
                self.sensor_dropdown,
                self.color_quality_dropdown,
                self.particle_count_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )

        goal_box = widgets.VBox(
            [
                widgets.HTML("<b>Manual Goal</b>"),
                self.goal_row_input,
                self.goal_col_input,
                self.set_goal_button,
                self.knowledge_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )

        self.controls = widgets.VBox(
            [
                widgets.HBox([self.next_button, self.reset_button, self.stats_label]),
                widgets.HBox([goal_box, pf_uncertainty_box]),
                widgets.HBox([self.execute_button, self.pause_button]),
            ]
        )

        # Event handlers
        self.next_button.on_click(self._on_next_click)
        self.reset_button.on_click(self._on_reset_click)
        self.execute_button.on_click(self._on_execute_click)
        self.pause_button.on_click(self._on_pause_click)
        self.set_goal_button.on_click(self._on_set_goal_click)
        self.pf_toggle.observe(self._on_pf_toggle_change, names="value")
        self.deterministic_toggle.observe(self._on_deterministic_change, names="value")
        self.sensor_dropdown.observe(self._on_sensor_change, names="value")
        self.slip_type_dropdown.observe(self._on_slip_type_change, names="value")
        self.color_quality_dropdown.observe(
            self._on_color_quality_change, names="value"
        )
        self.particle_count_dropdown.observe(
            self._on_particle_count_change, names="value"
        )
        self.knowledge_dropdown.observe(self._on_knowledge_change, names="value")

        # Initialize environment goal
        self._on_set_goal_click(None)

    def _on_set_goal_click(self, b):
        """Callback for the 'Set Goal' button."""
        goal = (self.goal_row_input.value, self.goal_col_input.value)
        self.interface.env.set_goal(goal)
        # Reset ValueIterationAgent if it's being used
        if isinstance(self.agent, ValueIterationAgent):
            self.agent._last_goal = None
        self._update_display()

    def _on_particle_count_change(self, change):
        """Callback for the particle count dropdown."""
        new_count = change["new"]
        if self.interface.pf:
            from .particle_filter import ParticleFilter

            self.interface.pf = ParticleFilter(
                rows=self.interface.env.rows,
                cols=self.interface.env.cols,
                num_particles=new_count,
                rng=self.interface.pf.rng,
            )
        self._update_display()

    def _run_execution(self):
        """Runs the execution loop."""
        try:
            target = (self.goal_row_input.value, self.goal_col_input.value)
            self.interface.env.set_goal(target)
            self.interface.terminated = False
            self.interface.truncated = False

            while True:
                if not self.executing:
                    return

                while self.paused:
                    time.sleep(0.1)
                    if not self.executing:
                        return

                if self.knowledge_dropdown.value == "estimated" and self.interface.pf:
                    curr_pos = tuple(
                        self.interface.pf.get_estimated_position()["cell_pos"]
                    )
                else:
                    curr_pos = tuple(self.interface.env.agent_pos)

                if curr_pos == target:
                    break

                self._on_next_click(None)
                time.sleep(0.5)

                if self.interface.is_terminated():
                    break
        finally:
            self.executing = False


class AdversarialColabGUI(PFColabGUI):
    """A GUI for the CustomGrid environment focusing on Adversarial Search and the Particle Filter."""

    def __init__(
        self,
        agent_class: Type[Agent] = MinimaxAgent,
        slip_probability: float = 0.1,
    ):
        """Initializes the AdversarialColabGUI.

        Args:
            agent_class (Type[Agent]): The agent class to use for the agent.
            slip_probability (float): Probability of slipping.
        """
        super().__init__(agent_class=agent_class, slip_probability=slip_probability)

        # Override interface to use ghost
        self.interface.env.use_ghost = True

        # Add Adversarial Widgets
        self.agent_dropdown = widgets.Dropdown(
            options=[
                ("Minimax", "minimax"),
                ("Expectimax", "expectimax"),
                ("Value Iteration", "value_iteration"),
                ("Q-Learning", "q_learning"),
                ("Random", "random"),
            ],
            value=(
                "minimax"
                if agent_class == MinimaxAgent
                else "expectimax" if agent_class == ExpectimaxAgent else "random"
            ),
            description="Agent Type:",
        )
        self.ghost_dropdown = widgets.Dropdown(
            options=[
                ("Chase Agent", "chase"),
                ("Random", "random"),
                ("Minimax", "minimax"),
            ],
            value="chase",
            description="Ghost Type:",
        )
        self.use_ghost_toggle = widgets.Checkbox(value=True, description="Use Ghost")

        # Re-group Layout
        ghost_box = widgets.VBox(
            [
                widgets.HTML("<b>Ghost Settings</b>"),
                self.use_ghost_toggle,
                self.ghost_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )

        # We need to reconstruct the boxes to include the new widgets
        pf_uncertainty_box = self.controls.children[1].children[1]
        goal_box = self.controls.children[1].children[0]

        # Add agent_dropdown to goal_box or pf_uncertainty_box?
        # In ColabGUI it's in its own box or grouped differently.
        # Let's put it in a new box for Agent Settings.
        agent_box = widgets.VBox(
            [
                widgets.HTML("<b>Agent Settings</b>"),
                self.agent_dropdown,
                self.knowledge_dropdown,
            ],
            layout=widgets.Layout(border="1px solid lightgray", padding="5px"),
        )

        # Remove knowledge_dropdown from goal_box as it's now in agent_box
        goal_box.children = [
            c for c in goal_box.children if c != self.knowledge_dropdown
        ]

        self.controls = widgets.VBox(
            [
                widgets.HBox([self.next_button, self.reset_button, self.stats_label]),
                widgets.HBox([goal_box, agent_box]),
                widgets.HBox([ghost_box, pf_uncertainty_box]),
                widgets.HBox([self.execute_button, self.pause_button]),
            ]
        )

        # Event handlers
        self.agent_dropdown.observe(self._on_agent_change, names="value")
        self.ghost_dropdown.observe(self._on_ghost_change, names="value")
        self.use_ghost_toggle.observe(self._on_use_ghost_change, names="value")
