function A = column_normalize(A)
    A = A - diag(diag(A));
    col = full(sum(A, 1));
    over = col > 1;
    if any(over)
        A(:, over) = A(:, over) ./ col(over);
    end
end
