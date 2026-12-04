"""CS strategy for XGBoost: ClientSelectionStrategy (profiling + core buckets + fillers) + CustomFedXgbBagging."""
from collections.abc import Iterable

from flwr.app import ArrayRecord, ConfigRecord, Message
from flwr.serverapp import Grid

from common.strategies.clientSelectionStrategy import ClientSelectionStrategy
from common.strategies.customFedXgbBagging import CustomFedXgbBagging


class ClientSelectionXgbBagging(ClientSelectionStrategy, CustomFedXgbBagging):
    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                        grid: Grid) -> Iterable[Message]:
        self._ensure_single_array(arrays)
        self.current_bst = arrays["0"].numpy().tobytes()
        return super().configure_train(server_round, arrays, config, grid)
