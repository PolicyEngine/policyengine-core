"""Example dataset of the country template: three people in two households."""

from policyengine_core.country_template.constants import COUNTRY_DIR
from policyengine_core.data import Dataset
from policyengine_core.periods import ETERNITY, MONTH, period


class CountryTemplateDataset(Dataset):
    """Example dataset of three people in two households, stored as time-period arrays.

    It is stored in ``data/storage/country_template_dataset.h5`` in the
    template's folder.
    """

    # Specify metadata used to describe and store the dataset.
    name = "country_template_dataset"
    label = "Country template dataset"
    file_path = COUNTRY_DIR / "data" / "storage" / "country_template_dataset.h5"
    data_format = Dataset.TIME_PERIOD_ARRAYS

    # The generation function is the most important part: it defines
    # how the dataset is generated from the raw data for a given year.
    def generate(self) -> None:
        """Write the dataset's fixed example values to its HDF5 file.

        It writes the people's and households' IDs, the household each person
        belongs to and their role in it, salaries and accommodation sizes for
        2022-01, and household weights for 2022.
        """
        person_id = [0, 1, 2]
        household_id = [0, 1]
        person_household_id = [0, 0, 1]
        person_household_role = ["parent", "child", "parent"]
        salary = [100, 0, 200]
        salary_time_period = period("2022-01")
        weight = [1e6, 1.2e6]
        weight_time_period = period("2022")
        data = {
            "person_id": {ETERNITY: person_id},
            "household_id": {ETERNITY: household_id},
            "person_household_id": {ETERNITY: person_household_id},
            "person_household_role": {ETERNITY: person_household_role},
            "salary": {salary_time_period: salary},
            "accommodation_size": {salary_time_period: [200, 300]},
            "household_weight": {weight_time_period: weight},
        }
        self.save_dataset(data)
