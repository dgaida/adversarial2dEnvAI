"""Handles task interpretation using LLM and optimal path planning."""

import json
import re
import numpy as np
from typing import Any, List, Optional, Tuple
from llm_client import APIKeyNotFoundError, LLMClient
from .actions import Action
from .env import CustomGridEnv
from .logger import get_logger

logger = get_logger(__name__)

#: LLM provider used by default (KI Connect, via the university account).
DEFAULT_API_CHOICE = "kiconnect"
#: Model used by default; the name as KI Connect lists it.
DEFAULT_LLM = "openai-gpt5.5"
#: Guide that explains how to create a KI Connect API key.
API_KEY_GUIDE_URL = (
    "https://dgaida.github.io/llm_client/dev/tutorials/rag-chatbot/"
    "#ki-connect-api-key-erstellen"
)


def _is_auth_error(error: BaseException) -> bool:
    """Tells whether an error (or its cause) is an HTTP 401/403 from the provider.

    Args:
        error (BaseException): The exception raised by ``llm_client``.

    Returns:
        bool: ``True`` if the provider rejected the API key.
    """
    while error is not None:
        if getattr(error, "status_code", None) in (401, 403):
            return True
        error = error.__cause__
    return False


class TaskPlanner:
    """Handles task interpretation using LLM and optimal path planning.

    Attributes:
        env (CustomGridEnv): The environment the planner works on.
        llm_client (Optional[LLMClient]): The language model client, or ``None``
            if the LLM is disabled or could not be set up.
        llm_error (Optional[str]): Why the LLM is unavailable, or ``None``.
    """

    def __init__(
        self,
        env: CustomGridEnv,
        use_llm: bool = True,
        api_choice: str = DEFAULT_API_CHOICE,
        llm: str = DEFAULT_LLM,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        **llm_kwargs: Any,
    ) -> None:
        """Initializes the TaskPlanner.

        Args:
            env (CustomGridEnv): The environment instance.
            use_llm (bool): Whether to set up the language model. Pass ``False``
                if only the TSP solver and Value Iteration are needed.
            api_choice (str): LLM provider as understood by ``llm_client``, e.g.
                ``"kiconnect"``, ``"groq"``, ``"openai"`` or ``"gemini"``.
            llm (str): Model name as listed by that provider.
            temperature (float): Sampling temperature. GPT-5 models on KI Connect
                only accept 1.0; lower values suit other models better.
            max_tokens (int): Token budget for the answer. Reasoning models count
                their hidden reasoning against it, so keep it generous.
            **llm_kwargs: Further keyword arguments for ``LLMClient``, e.g.
                ``secrets_path``.
        """
        self.env = env
        self.llm_client: Optional[LLMClient] = None
        self.llm_error: Optional[str] = None
        self.api_choice = api_choice
        self.llm = llm

        if not use_llm:
            self.llm_error = "LLM disabled (use_llm=False)."
            return

        try:
            client = LLMClient(
                llm=llm,
                api_choice=api_choice,
                temperature=temperature,
                max_tokens=max_tokens,
                **llm_kwargs,
            )
        except Exception as e:
            self.llm_error = (
                f"Could not set up the LLM '{llm}' via '{api_choice}': "
                f"{str(e).rstrip('.')}."
            )
            if isinstance(e, APIKeyNotFoundError):
                self.llm_error += f" How to create an API key: {API_KEY_GUIDE_URL}"
            logger.warning(self.llm_error)
            return

        # llm_client silently switches to an arbitrary model if the requested one
        # does not exist. Such a substitute often produces unusable plans, so we
        # refuse it and ask for an explicit model instead.
        if client.llm != llm:
            self.llm_error = (
                f"Model '{llm}' is not available via '{api_choice}' "
                f"(llm_client would have used '{client.llm}'). Pass an available "
                "model with llm=...; the log above lists them."
            )
            logger.warning(self.llm_error)
            return

        self.llm_client = client
        logger.info(f"Task planning uses {self.llm_description}.")

    @property
    def llm_description(self) -> str:
        """Returns a short, human-readable description of the configured LLM.

        Returns:
            str: Provider and model, e.g. ``"openai-gpt5.5 via kiconnect"``.
        """
        return f"{self.llm} via {self.api_choice}"

    def identify_targets(
        self, task_description: str
    ) -> Tuple[List[Tuple[int, int]], str]:
        """Identifies target coordinates from a natural language task description.

        Args:
            task_description (str): The task description.

        Returns:
            Tuple[List[Tuple[int, int]], str]: List of (row, col) coordinates and
                the text to show the user: the raw LLM response, or an
                explanation of what went wrong.
        """
        if self.llm_client is None:
            message = f"LLMClient not initialized. {self.llm_error or ''}".strip()
            logger.error(message)
            return [], message

        if not task_description.strip():
            return [], "Please enter a task first."

        grid_desc = self.env.get_grid_description()

        system_prompt = (
            "Du bist ein hilfreicher Assistent, der Navigationsaufgaben in einem 4x5 Grid interpretiert. Deine einzige Aufgabe ist es, die Koordinaten der im Text genannten Felder zu identifizieren. Ein nachgelagerter TSP-Solver wird die optimale Reihenfolge berechnen, daher musst du die Felder lediglich in der Reihenfolge ihrer Nennung auflisten. Plane KEINE optimale Tour und ändere NICHT die Reihenfolge der Felder. Gib die Koordinaten genau in der Reihenfolge zurück, in der sie in der Aufgabenstellung erscheinen. Versuche NICHT, den Pfad zu optimieren oder den Ausgangsort einzubeziehen, sofern er nicht explizit als zu besuchendes Feld genannt wurde. "
            "Hier ist die Beschreibung des Grids:\n"
            f"{grid_desc}\n"
            "Gib die Koordinaten der zu besuchenden Felder in der Reihenfolge zurück, "
            "in der sie im Text genannt werden. "
            "Antworte AUSSCHLIESSLICH mit einem JSON-Array von Listen, z.B. [[0, 1], [2, 3]]. Erkläre nichts, schreibe keinen Text vor oder nach dem JSON und nutze absolut keine <think> Tags."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_description},
        ]

        logger.debug(f"System prompt: {system_prompt}")
        logger.debug(f"Task description: {task_description}")

        try:
            response = self.llm_client.chat_completion(messages)
        except Exception as e:
            message = f"LLM request failed: {e}"
            if _is_auth_error(e):
                message += (
                    f"\nThe API key seems to be invalid. How to create one: "
                    f"{API_KEY_GUIDE_URL}"
                )
            logger.error(message)
            return [], message
        logger.debug(f"Raw LLM response: {response}")

        if not response or not response.strip():
            message = (
                "The LLM returned an empty answer. Please try again; reasoning "
                "models may also need a larger max_tokens."
            )
            logger.warning(message)
            return [], message

        json_text = self._extract_json_array(response)
        if json_text is None:
            logger.warning(f"No JSON array found in LLM response: {response[:100]}...")
            return [], response

        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as e:
            logger.error(f"Could not parse LLM response as JSON: {e}: {json_text}")
            return [], response

        targets, invalid = self._validate_targets(parsed)
        if invalid:
            note = f"Ignored entries that are not cells of the grid: {invalid}"
            logger.warning(note)
            response = f"{response}\n\n({note})"
        return targets, response

    @staticmethod
    def _extract_json_array(response: str) -> Optional[str]:
        """Extracts the JSON array of coordinates from a raw LLM response.

        Removes ``<think>`` blocks (also truncated ones), then looks for a
        ``[[...]]`` pattern and falls back to Markdown code blocks.

        Args:
            response (str): The raw LLM response.

        Returns:
            Optional[str]: The text of the JSON array, or ``None`` if there is none.
        """
        clean = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        # Remove anything before a leftover </think> (e.g. truncated response)
        if "</think>" in clean:
            clean = clean.split("</think>")[-1]
        # Remove an unclosed <think> tag at the beginning
        if "<think>" in clean:
            clean = clean.split("<think>")[-1]

        match = re.search(r"\[\s*\[.*\]\s*\]", clean, re.DOTALL)
        if match:
            return match.group(0)

        clean = clean.strip()
        code_match = re.search(r"```(?:json)?\s*(.*?)\s*```", clean, re.DOTALL)
        if code_match:
            clean = code_match.group(1)
        return clean if clean.startswith("[") else None

    def _validate_targets(self, parsed: Any) -> Tuple[List[Tuple[int, int]], List[Any]]:
        """Keeps only entries that are valid (row, col) cells of the grid.

        Args:
            parsed (Any): The parsed JSON value returned by the LLM.

        Returns:
            Tuple[List[Tuple[int, int]], List[Any]]: The valid cells and the
                rejected entries.
        """
        if not isinstance(parsed, list):
            return [], [parsed]
        valid: List[Tuple[int, int]] = []
        invalid: List[Any] = []
        for entry in parsed:
            if (
                isinstance(entry, (list, tuple))
                and len(entry) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in entry)
                and 0 <= entry[0] < self.env.rows
                and 0 <= entry[1] < self.env.cols
            ):
                valid.append((entry[0], entry[1]))
            else:
                invalid.append(entry)
        return valid, invalid

    def value_iteration(
        self, goal_pos: Tuple[int, int], theta: float = 0.0001
    ) -> np.ndarray:
        """Computes optimal values for each cell using value iteration.

        Simplifications compared to the general Bellman update: transitions are
        deterministic (slipping is ignored), the ghost is ignored, every step costs
        -1 with discount 0.9, and the goal's value is fixed to 100 instead of
        receiving a reward when it is entered. The resulting greedy policy
        follows a shortest path to the goal.

        Args:
            goal_pos (Tuple[int, int]): The target position.
            theta (float): Convergence threshold.

        Returns:
            np.ndarray: Value function.
        """
        V = np.zeros((self.env.rows, self.env.cols))
        gamma = 0.9  # Discount factor

        while True:
            delta = 0
            for r in range(self.env.rows):
                for c in range(self.env.cols):
                    v = V[r, c]
                    if (r, c) == goal_pos:
                        V[r, c] = 100.0
                        delta = max(delta, abs(v - V[r, c]))
                        continue

                    action_values = []
                    for action in Action:
                        next_pos = self.env._move_entity([r, c], action)
                        reward = -1.0  # Step penalty
                        action_values.append(
                            reward + gamma * V[next_pos[0], next_pos[1]]
                        )

                    V[r, c] = max(action_values)
                    delta = max(delta, abs(v - V[r, c]))

            if delta < theta:
                break
        return V

    def get_optimal_action(self, current_pos: Tuple[int, int], V: np.ndarray) -> Action:
        """Determines the best action from current_pos based on value function V.

        Args:
            current_pos (Tuple[int, int]): Current position.
            V (np.ndarray): Value function.

        Returns:
            Action: Best action.
        """
        action_values = []
        for action in Action:
            next_pos = self.env._move_entity(list(current_pos), action)
            # If we are already at the goal, any action might be returned.
            # But the goal itself should have the highest value.
            action_values.append(V[next_pos[0], next_pos[1]])

        # On ties np.argmax takes the first action in the order of Action.
        return Action(int(np.argmax(action_values)))

    def solve_tsp(
        self, start_pos: Tuple[int, int], targets: List[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """Solves a simple TSP to find the optimal visiting order.

        Args:
            start_pos (Tuple[int, int]): Starting position.
            targets (List[Tuple[int, int]]): Target positions.

        Returns:
            List[Tuple[int, int]]: Optimal order of targets.
        """
        import itertools

        if not targets:
            return []

        all_points = [start_pos] + targets
        # Precompute distances using BFS (shortest path)
        dist_matrix = {}
        for p1 in all_points:
            for p2 in all_points:
                dist_matrix[(p1, p2)] = self.env._calculate_shortest_path_distance(
                    list(p1), list(p2)
                )

        best_perm = None
        min_dist = float("inf")

        for perm in itertools.permutations(targets):
            current_dist = 0
            curr = start_pos
            for target in perm:
                current_dist += dist_matrix[(curr, target)]
                curr = target
            current_dist += dist_matrix[(curr, start_pos)]  # Return to start

            if current_dist < min_dist:
                min_dist = current_dist
                best_perm = perm

        return list(best_perm) if best_perm else []

    def get_path(
        self, start_pos: Tuple[int, int], goal_pos: Tuple[int, int]
    ) -> List[int]:
        """Gets the list of actions for the optimal path from start to goal.

        Args:
            start_pos (Tuple[int, int]): Start position.
            goal_pos (Tuple[int, int]): Goal position.

        Returns:
            List[int]: List of actions.
        """
        if start_pos == goal_pos:
            return []

        V = self.value_iteration(goal_pos)
        path = []
        curr = start_pos
        max_steps = self.env.rows * self.env.cols * 2  # Safety margin
        steps = 0
        while tuple(curr) != goal_pos and steps < max_steps:
            action = self.get_optimal_action(tuple(curr), V)
            new_pos = self.env._move_entity(list(curr), action)
            if tuple(new_pos) == tuple(curr):
                # We are stuck? This should not happen with value iteration on this grid
                # unless there is no path.
                break
            path.append(action)
            curr = new_pos
            steps += 1
        return path
