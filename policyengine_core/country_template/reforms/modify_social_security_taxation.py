"""Reform that changes the brackets of the social security contribution scale.

A reform is a set of modifications to be applied to a reference tax and benefit system
to carry out experiments.

See https://openfisca.org/doc/key-concepts/reforms.html
"""

# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
from policyengine_core.parameters import ParameterScaleBracket
from policyengine_core.reforms import Reform


class modify_social_security_taxation(Reform):
    """Reform that changes the brackets of ``taxes.social_security_contribution``.

    It adds 0.1 to every rate of the second bracket, removes the first bracket,
    and adds a bracket with a rate of 0.4 from a threshold of 40,000, starting on
    2017-01-01.
    """

    def apply(self) -> None:
        """Apply reform.

        A reform always defines an `apply` method that builds the reformed tax and
        benefit system from the reference one.
        See https://openfisca.org/doc/coding-the-legislation/reforms.html#writing-a-reform

        Our reform modifies the `social_security_contribution` parameter, which is a
        scale.
        This parameter is declared in
        `parameters/taxes/social_security_contribution.yaml`.

        See https://openfisca.org/doc/coding-the-legislation/legislation_parameters.html
        """
        self.modify_parameters(modifier_function=self.modify_brackets)

    @staticmethod
    def modify_brackets(parameters):
        """Social security taxation reform.

        This function takes an argument `parameters` which is a in-memory representation
        of the YAML parameters. It can be modified and must be returned.
        """
        # Access the right parameter node:
        scale = parameters.taxes.social_security_contribution
        brackets = scale.brackets

        # Add 0.1 to the rates of the second bracket, keeping the same thresholds:
        for rate in brackets[1].rate.values_list:
            rate.value += 0.1

        # Remove the first bracket:
        del brackets[0]

        # Add a new bracket with a higher tax rate for rich people:
        new_bracket = ParameterScaleBracket(
            "new_bracket",
            data={
                "rate": {"2017-01-01": {"value": 0.4}},
                "threshold": {"2017-01-01": {"value": 40000}},
            },
        )
        # Link the bracket to its scale, so that updates to it clear cached
        # values and mark the scale and its ancestors as modified.
        new_bracket.parent = scale
        brackets.append(new_bracket)

        return parameters
